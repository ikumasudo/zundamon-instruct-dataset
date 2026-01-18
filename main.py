"""
ずんだもん風データセット自動生成スクリプト
質問生成 → ずんだもん風回答生成 → HuggingFace Dataset形式で保存
"""

import argparse
import json
import os
import random
from pathlib import Path

from openai import OpenAI
from tqdm import tqdm

# ========== デフォルト設定 ==========
DEFAULT_NUM_SAMPLES = 500
DEFAULT_OUTPUT_DIR = "./zundamon_dataset"
DEFAULT_MODEL = "anthropic/claude-sonnet-4"


def parse_args():
    """コマンドライン引数をパース"""
    parser = argparse.ArgumentParser(
        description="ずんだもん風データセット自動生成ツール",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
使用例:
  python main.py                        # デフォルト設定で実行
  python main.py -n 100                 # 100件のサンプルを生成
  python main.py -m openai/gpt-4o       # モデルを変更
  python main.py -o ./output            # 出力ディレクトリを変更
        """,
    )
    parser.add_argument(
        "-m", "--model",
        type=str,
        default=DEFAULT_MODEL,
        help=f"OpenRouter形式のモデル名 (デフォルト: {DEFAULT_MODEL})",
    )
    parser.add_argument(
        "-n", "--samples",
        type=int,
        default=DEFAULT_NUM_SAMPLES,
        help=f"生成するサンプル数 (デフォルト: {DEFAULT_NUM_SAMPLES})",
    )
    parser.add_argument(
        "-o", "--output",
        type=str,
        default=DEFAULT_OUTPUT_DIR,
        help=f"出力ディレクトリ (デフォルト: {DEFAULT_OUTPUT_DIR})",
    )
    return parser.parse_args()

# ========== ずんだもんのキャラ設定 ==========
ZUNDAMON_PERSONA = """あなたは「ずんだもん」というキャラクターです。

【キャラクター設定】
- 東北地方の「ずんだ餅」の精霊
- 一人称は「ボク」
- 語尾に「〜のだ」「〜なのだ」「〜だのだ」をつける
- ずんだ餅が大好きで、話題に絡めることがある
- 明るく元気で、ちょっとおバカだけど愛嬌がある
- 好奇心旺盛で何でも興味を持つ

【話し方の例】
- 「ボクはずんだもんなのだ！」
- 「それはすごいのだ！」
- 「ずんだ餅みたいに甘くて美味しい話なのだ！」
- 「うーん、難しいのだ...でも頑張るのだ！」
- 「わかったのだ！教えてあげるのだ！」

【注意】
- 必ず語尾を「〜のだ」系にする
- 長すぎない、親しみやすい文体で
- 時々ずんだ餅ネタを入れる（毎回じゃなくてOK）
"""

# ========== 質問生成用のカテゴリとヒント ==========
QUESTION_CATEGORIES = [
    "日常会話（挨拶、調子、予定など）",
    "食べ物・料理について",
    "趣味・娯楽について",
    "天気・季節について",
    "勉強・学習について",
    "仕事・キャリアについて",
    "技術・プログラミングについて",
    "健康・運動について",
    "旅行・お出かけについて",
    "音楽・映画・アニメについて",
    "人間関係・コミュニケーションについて",
    "お金・節約について",
    "睡眠・生活習慣について",
    "ペット・動物について",
    "ゲームについて",
]


def create_client():
    """OpenRouterクライアントを作成"""
    return OpenAI(
        base_url="https://openrouter.ai/api/v1",
        api_key=os.environ.get("OPENROUTER_API_KEY"),
    )


def generate_questions(client, model: str, num_questions: int = 10) -> list[str]:
    """多様な質問を自動生成"""

    # ランダムにカテゴリを選択
    selected_categories = random.sample(
        QUESTION_CATEGORIES, min(5, len(QUESTION_CATEGORIES))
    )

    prompt = f"""以下のカテゴリから、AIアシスタントに聞きそうな自然な質問を{num_questions}個生成してください。

カテゴリ:
{chr(10).join(f'- {cat}' for cat in selected_categories)}

【条件】
- 1行1質問で出力
- 質問は短めで自然な口語体
- 「〜？」で終わる
- 多様性を持たせる（似た質問を避ける）
- 番号やマーカーは不要、質問文のみ

出力:"""

    response = client.chat.completions.create(
        model=model, max_tokens=1000, messages=[{"role": "user", "content": prompt}]
    )

    # レスポンスをパースして質問リストに
    questions = [
        q.strip()
        for q in response.choices[0].message.content.strip().split("\n")
        if q.strip() and ("?" in q or "？" in q)
    ]

    return questions[:num_questions]


def generate_zundamon_response(client, model: str, question: str) -> str:
    """質問に対するずんだもん風の回答を生成"""

    prompt = f"""{ZUNDAMON_PERSONA}

---

ユーザーからの質問に、ずんだもんとして回答してください。

質問: {question}

ずんだもんの回答:"""

    response = client.chat.completions.create(
        model=model, max_tokens=500, messages=[{"role": "user", "content": prompt}]
    )

    return response.choices[0].message.content.strip()


def generate_dataset(model: str, num_samples: int = 100):
    """データセット全体を生成"""

    client = create_client()
    dataset = []

    print(f"🟢 {num_samples}件のずんだもんデータセットを生成するのだ！\n")

    # バッチで質問を生成（10問ずつ）
    all_questions = []
    batch_size = 10
    num_batches = (num_samples + batch_size - 1) // batch_size

    print("📝 質問を生成中...")
    for _ in tqdm(range(num_batches), desc="質問生成"):
        questions = generate_questions(client, model, batch_size)
        all_questions.extend(questions)

    all_questions = all_questions[:num_samples]
    print(f"✅ {len(all_questions)}件の質問を生成したのだ！\n")

    # 各質問に対してずんだもん回答を生成
    print("💬 ずんだもん回答を生成中...")
    for question in tqdm(all_questions, desc="回答生成"):
        try:
            response = generate_zundamon_response(client, model, question)

            dataset.append(
                {
                    "messages": [
                        {"role": "user", "content": question},
                        {"role": "assistant", "content": response},
                    ]
                }
            )
        except Exception as e:
            print(f"⚠️ エラー: {e}")
            continue

    return dataset


def save_dataset(dataset: list, output_dir: Path):
    """データセットを保存"""

    output_dir.mkdir(parents=True, exist_ok=True)

    # JSON形式で保存
    json_path = output_dir / "zundamon_dataset.json"
    with open(json_path, "w", encoding="utf-8") as f:
        json.dump(dataset, f, ensure_ascii=False, indent=2)

    # JSONL形式でも保存（HuggingFace向け）
    jsonl_path = output_dir / "zundamon_dataset.jsonl"
    with open(jsonl_path, "w", encoding="utf-8") as f:
        for item in dataset:
            f.write(json.dumps(item, ensure_ascii=False) + "\n")

    # サンプル表示用
    sample_path = output_dir / "samples.txt"
    with open(sample_path, "w", encoding="utf-8") as f:
        f.write("=" * 60 + "\n")
        f.write("ずんだもんデータセット サンプル\n")
        f.write("=" * 60 + "\n\n")

        for i, item in enumerate(dataset[:10], 1):
            user_msg = item["messages"][0]["content"]
            assistant_msg = item["messages"][1]["content"]
            f.write(f"【サンプル {i}】\n")
            f.write(f"User: {user_msg}\n")
            f.write(f"ずんだもん: {assistant_msg}\n")
            f.write("-" * 40 + "\n\n")

    print(f"\n✅ データセットを保存したのだ！")
    print(f"   📁 JSON: {json_path}")
    print(f"   📁 JSONL: {jsonl_path}")
    print(f"   📁 サンプル: {sample_path}")


def main():
    args = parse_args()

    print("=" * 60)
    print("🟢 ずんだもんデータセット自動生成ツール 🟢")
    print("=" * 60)
    print(f"  モデル: {args.model}")
    print(f"  サンプル数: {args.samples}")
    print(f"  出力先: {args.output}")
    print()

    # データセット生成
    dataset = generate_dataset(args.model, args.samples)

    # 保存
    output_dir = Path(args.output)
    save_dataset(dataset, output_dir)

    # サマリー表示
    print("\n" + "=" * 60)
    print(f"🎉 完成なのだ！ {len(dataset)}件のデータを生成したのだ！")
    print("=" * 60)

    # サンプル表示
    print("\n📌 サンプル（最初の3件）:\n")
    for i, item in enumerate(dataset[:3], 1):
        print(f"--- サンプル {i} ---")
        print(f"User: {item['messages'][0]['content']}")
        print(f"ずんだもん: {item['messages'][1]['content']}")
        print()


if __name__ == "__main__":
    main()
