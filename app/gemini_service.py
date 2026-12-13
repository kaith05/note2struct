import os
from google import genai
from google.genai import types

# APIクライアントの初期化（環境変数のGEMINI_API_KEYを自動読み込み）
client = genai.Client()

async def analyze_note_image(image_bytes: bytes, mode: str, mime_type: str = "image/jpeg") -> dict:
    """
    Gemini APIを使用して画像を解析し、指定されたモードに応じた構造化データとMermaidコードを生成する
    """
    # モードに応じたプロンプトの切り替え
    mode_instructions = {
        "diagram": "手書きの図解やフローチャートを解析し、構造を把握しやすいようにMermaid.jsのコード（graph TDなど）を必ず含めて、全体的な解説とともにMarkdown形式で出力してください。",
        "minutes": "手書きのノートやメモを綺麗な議事録・要約として構造化し、Markdown形式で出力してください。Mermaidコードは不要です。",
        "slides": "手書きの内容からプレゼンテーションのスライド構成案（スライドごとのタイトルと箇条書きのポイント）を作成し、Markdown形式で出力してください。"
    }

    instruction = mode_instructions.get(mode, mode_instructions["diagram"])

    prompt = f"""
    あなたは優秀なAIアシスタントです。提供された手書きのメモや図解の画像を読み取り、構造化してください。
    
    【指示】
    {instruction}
    
    【出力フォーマット】
    以下のJSON形式で厳密に出力してください（Markdownの ```json ... ``` タグで囲んでください）。
    {{
      "title": "ノートのタイトル（簡潔に）",
      "content_md": "Markdown形式で記述された詳細な構造化テキスト・要約・解説",
      "mermaid_code": "図解モードの場合のみ有効なMermaid.jsの構文コード（例: graph TD\\n  A --> B）。図解モード以外や不要な場合は空文字 \"\""
    }}
    """

    # Gemini 3.8 Flashなどのモデルを使用してマルチモーダル解析を実行
    response = client.models.generate_content(
        model='gemini-3.8-flash',
        contents=[
            types.Part.from_bytes(
                data=image_bytes,
                mime_type=mime_type,
            ),
            prompt
        ],
    )

    text_result = response.text
    
    # JSONの抽出とパース処理
    import json
    import re
    try:
        # ```json から ``` の中身を抽出
        match = re.search(r'```(?:json)?\s*(\{.*?\})\s*```', text_result, re.DOTALL)
        if match:
            json_str = match.group(1)
        else:
            json_str = text_result.strip()
            
        data = json.loads(json_str)
        return {
            "title": data.get("title", "無題のノート"),
            "content_md": data.get("content_md", text_result),
            "mermaid_code": data.get("mermaid_code", "")
        }
    except Exception as e:
        # パースに失敗した場合は生テキストをそのまま返すフォールバック
        return {
            "title": "解析結果",
            "content_md": text_result,
            "mermaid_code": ""
        }