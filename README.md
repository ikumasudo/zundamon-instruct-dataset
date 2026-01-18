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
# デフォルト設定で実行
uv run python main.py

# サンプル数を指定
uv run python main.py -n 100

# モデルを指定
uv run python main.py -m openai/gpt-4o

# 出力ディレクトリを指定
uv run python main.py -o ./output

# 複数オプションを組み合わせ
uv run python main.py -n 200 -m anthropic/claude-sonnet-4 -o ./my_dataset

# ヘルプを表示
uv run python main.py --help
```

実行すると、指定した出力ディレクトリ（デフォルト: `./zundamon_dataset/`）に以下のファイルが生成されます：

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

## CLIオプション

| オプション | 短縮形 | デフォルト値 | 説明 |
|-----------|--------|-------------|------|
| `--model` | `-m` | `anthropic/claude-sonnet-4` | OpenRouter形式のモデル名 |
| `--samples` | `-n` | `500` | 生成するサンプル数 |
| `--output` | `-o` | `./zundamon_dataset` | 出力ディレクトリ |

利用可能なモデル例：
- `anthropic/claude-sonnet-4` - Claude Sonnet 4
- `anthropic/claude-3-haiku` - Claude 3 Haiku（高速・低コスト）
- `openai/gpt-4o-mini` - GPT-4o mini（低コスト）

## ライセンス

MIT License
