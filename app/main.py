import asyncio
import json
import os
from google import genai
from google.genai import types
from google.genai.errors import APIError
from pydantic import BaseModel, Field


class NoteAnalysisResult(BaseModel):
    title: str = Field(description="内容を表す簡潔なタイトル")
    content_md: str = Field(description="モードに応じた構造化Markdownテキスト")
    mermaid_code: str = Field(
        default="",
        description="Mermaid.jsの図解コード。diagramモードでは必須。それ以外では空文字または補助的な図のみ。",
    )


MODE_INSTRUCTIONS = {
    "diagram": """
あなたは「図解・イラストの簡略化」に特化したアシスタントです。
画像内の手書き図解やイラスト、メモを読み取り、複雑さや装飾を削ぎ落として**分かりやすく簡略化**してください。
 
【出力ルール（content_md）】
必ず以下の見出し構成で出力してください：
## 簡略化の概要
（元の図・イラストが何を表しているかを2〜3文で説明）

## 簡略化のポイント
- 省略・統合した要素や、見やすく整理した工夫を箇条書きで記載

## 構成・流れの解説
- 主要な要素やステップの関係性を簡潔に説明

【出力ルール（mermaid_code）】
- 簡略化した構造を表す有効な Mermaid コード（例: `flowchart TD`）を必ず出力してください。
- ノードのラベルは短くし、日本語を使う場合はダブルクォーテーションで囲むなど構文エラーになりにくい書き方にしてください（例: `A["手書きメモ"] --> B["要点整理"]`）。
- 末尾に ```mermaid などのコードフェンスは含めず、Mermaidのコード本文のみを入れてください。
""",
    "minutes": """
あなたは「議事録・ノート要約」に特化したアシスタントです。
画像内の手書きメモやホワイトボード内容を、後から見返しやすい**議事録・要約フォーマット**に整理してください。

【出力ルール（content_md）】
必ず以下の見出し構成で出力してください（該当がない項目は「特になし」と記載）：
## 概要
（メモ全体の要点を2〜3行で要約）

## 抽出されたメモ・要点
- 読み取れた事実・数値・アイデア・イラストの意味を箇条書きで整理

## 決定事項・ネクストアクション
- 決まっていることや次にやるべきこと（担当・期限が書かれていれば併記。なければ「特になし」）

【出力ルール（mermaid_code）】
- 基本的には空文字 `""` にしてください（議事録・要約のテキスト構造化を優先）。
""",
    "slides": """
あなたは「プレゼン資料構成案」を作成するアシスタントです。
画像内の手書きメモや図解をもとに、**発表用スライドの構成案**を作成してください。

【出力ルール（content_md）】
3〜5枚程度のスライドに分け、以下の形式で出力してください：
### スライド 1：[スライドのタイトル]
- **スライド表記（要点）**：
  - スライドに載せる短い箇条書き（1項目15〜25文字目安）
- **発表メモ**：（聴衆に向けて話すときの補足・噛み砕いた説明）

（スライド 2、スライド 3... と続ける。最後のスライドは「まとめ・次のステップ」にする）

【出力ルール（mermaid_code）】
- 基本的には空文字 `""` にしてください（スライド構成案のテキスト出力を優先）。
""",
}


def _get_client() -> genai.Client:
    api_key = os.getenv("GEMINI_API_KEY")
    if api_key:
        return genai.Client(api_key=api_key)
    return genai.Client()


async def analyze_note_image(image_bytes: bytes, mode: str, mime_type: str = "image/jpeg") -> dict:
    normalized_mode = mode if mode in MODE_INSTRUCTIONS else "minutes"
    mode_prompt = MODE_INSTRUCTIONS[normalized_mode]

    system_instruction = (
        "あなたは手書きメモ・ホワイトボード・イラストを構造化する優秀なAIアシスタントです。"
        "画像にない事実を勝手に捏造せず、読み取れる情報をもとに指定されたモードの形式に厳密に従って出力してください。"
    )

    prompt = f"""
選択された変換モード: `{normalized_mode}`

{mode_prompt}
"""

    client = _get_client()
    model_name = os.getenv("GEMINI_MODEL", "gemini-2.5-flash")

    max_retries = 3
    last_error: Exception | None = None

    for attempt in range(max_retries):
        try:
            response = await client.aio.models.generate_content(
                model=model_name,
                contents=[
                    types.Part.from_bytes(data=image_bytes, mime_type=mime_type),
                    prompt,
                ],
                config=types.GenerateContentConfig(
                    system_instruction=system_instruction,
                    response_mime_type="application/json",
                    response_schema=NoteAnalysisResult,
                    temperature=0.3,
                ),
            )

            if not response.text:
                raise RuntimeError("Geminiからの応答が空でした。")

            parsed = json.loads(response.text)
            mermaid_code = (parsed.get("mermaid_code") or "").strip()
            # 万が一 ```mermaid で囲まれて返ってきた場合の保険
            if mermaid_code.startswith("```"):
                lines = mermaid_code.splitlines()
                lines = [line for line in lines if not line.strip().startswith("```")]
                mermaid_code = "\n".join(lines).strip()

            return {
                "title": (parsed.get("title") or "無題のノート").strip(),
                "content_md": (parsed.get("content_md") or "").strip(),
                "mermaid_code": mermaid_code,
            }

        except APIError as e:
            last_error = e
            # 503 UNAVAILABLE や 429 RATE_LIMIT などの一時的なエラーはリトライ
            if getattr(e, "code", None) in (429, 500, 503) and attempt < max_retries - 1:
                await asyncio.sleep(2 ** attempt)
                continue
            raise RuntimeError(f"Gemini APIエラー ({getattr(e, 'code', 'unknown')}): {e.message}") from e

        except Exception as e:
            last_error = e
            if attempt < max_retries - 1:
                await asyncio.sleep(1.5 * (attempt + 1))
                continue
            raise RuntimeError(f"画像解析中にエラーが発生しました: {e}") from e

    raise RuntimeError(f"再試行上限に達しました: {last_error}")