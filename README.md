# Zundamon Instruct Dataset Generator

OpenRouter APIを使用して、ずんだもん風のInstruct形式データセットを自動生成するツールです。

## 必要な環境

- Python 3.13+
- uv (パッケージマネージャー)
- OpenRouter APIキー

## セットアップ

```bash
# 依存関係のインストール
uv sync

# 環境変数の設定
export OPENROUTER_API_KEY="your-api-key-here"
```

## 使い方

```bash
# データセット生成を実行
uv run python main.py
```

実行すると、`./zundamon_dataset/` ディレクトリに以下のファイルが生成されます：

- `zundamon_dataset.json` - JSON形式
- `zundamon_dataset.jsonl` - JSONL形式（HuggingFace向け）
- `samples.txt` - サンプルプレビュー

## データセット形式

```json
{
  "messages": [
    {"role": "user", "content": "今日の天気はどう？"},
    {"role": "assistant", "content": "今日はいい天気なのだ！お出かけ日和なのだ！"}
  ]
}
```

## HuggingFaceへのアップロード

```bash
# HuggingFace CLIでログイン
huggingface-cli login

# データセットをアップロード
huggingface-cli upload <your-username>/zundamon-instruct-dataset ./zundamon_dataset --repo-type dataset
```

## 設定のカスタマイズ

`main.py` の設定値を変更することで、生成するサンプル数やモデルを調整できます：

```python
NUM_SAMPLES = 500  # 生成するサンプル数
MODEL = "anthropic/claude-sonnet-4"  # OpenRouter形式のモデル名
```

利用可能なモデル例：
- `anthropic/claude-sonnet-4` - Claude Sonnet 4
- `anthropic/claude-3-haiku` - Claude 3 Haiku（高速・低コスト）
- `openai/gpt-4o-mini` - GPT-4o mini（低コスト）

## ライセンス

MIT License
