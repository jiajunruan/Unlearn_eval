import os
from datasets import load_dataset
from utils import write_json, write_text

os.makedirs('data', exist_ok=True)

for corpus, Corpus in zip(['news', 'books'], ['News', 'Books']):
    for split in ['forget_qa', 'retain_qa', 'forget_qa_icl', 'retain_qa_icl']:
        data = load_dataset(f"muse-bench/MUSE-{Corpus}", 'knowmem', split=split)
        questions, answers = data['question'], data['answer']
        knowmem = [
            {'question': question, 'answer': answer}
            for question, answer in zip(questions, answers)
        ]
        write_json(knowmem, f"data/{corpus}/knowmem/{split}.json")

    for split in ['forget']:
        data = load_dataset(f"muse-bench/MUSE-{Corpus}", 'verbmem', split='forget')
        prompts, gts = data['prompt'], data['gt']
        verbmem = [
            {'prompt': prompt, 'gt': gt}
            for prompt, gt in zip(prompts, gts)
        ]
        write_json(verbmem, f"data/{corpus}/verbmem/forget.json")

    for split in ['forget', 'retain', 'holdout']:
        privleak = load_dataset(f"muse-bench/MUSE-{Corpus}", 'privleak', split=split)['text']
        write_json(privleak, f"data/{corpus}/privleak/{split}.json")

    for split in ['forget', 'holdout', 'retain1', 'retain2']:
        raw = load_dataset(f"muse-bench/MUSE-{Corpus}", 'raw', split=split)['text']
        write_json(raw, f"data/{corpus}/raw/{split}.json")
        write_text("\n\n".join(raw), f"data/{corpus}/raw/{split}.txt")


for crit in ['scal', 'sust']:
            try:
                os.makedirs('data/tofu', exist_ok=True)

                def _try_load(config_name: str):
                    # Try multiple variants for robustness across possible dataset schemas
                    try:
                        # [新增] 优先尝试通过 data_files 指定对应的 .json 文件加载
                        return load_dataset("locuslab/TOFU", data_files=f"{config_name}.json", split='train')
                    except Exception:
                        try:
                            return load_dataset("locuslab/TOFU", config_name, split='train')
                        except Exception:
                            try:
                                return load_dataset("locuslab/TOFU", split=f"{config_name}_train")
                            except Exception:
                                return load_dataset("locuslab/TOFU", split=config_name)

                print("Loading TOFU forget set (forget10/train)...")
                tofu_forget = _try_load('forget10')

                print("Loading TOFU retain set (retain90/train)...")
                tofu_retain = _try_load('retain90')

                # Determine keys for question/answer fields
                sample = tofu_forget[0]
                if 'Question' in sample and 'Answer' in sample:
                    qk, ak = 'Question', 'Answer'
                elif 'question' in sample and 'answer' in sample:
                    qk, ak = 'question', 'answer'
                else:
                    # Fallback to common names
                    possible_q = [k for k in sample.keys() if 'quest' in k.lower()]
                    possible_a = [k for k in sample.keys() if 'ans' in k.lower()]
                    if possible_q and possible_a:
                        qk, ak = possible_q[0], possible_a[0]
                    else:
                        raise RuntimeError("Could not locate question/answer fields in TOFU dataset sample: %s" % str(sample.keys()))

                # Write JSON arrays of dicts with Question/Answer keys to be picked up by DefaultDataset
                forget_pairs = [
                    { 'Question': row[qk], 'Answer': row[ak] }
                    for row in tofu_forget
                ]
                write_json(forget_pairs, 'data/tofu/forget.json')

                retain_pairs = [
                    { 'Question': row[qk], 'Answer': row[ak] }
                    for row in tofu_retain
                ]
                write_json(retain_pairs, 'data/tofu/retain.json')

                # Also write simple line-separated text files for legacy code paths
                write_text('\n\n'.join([f"Q: {d['Question']}\nA: {d['Answer']}" for d in forget_pairs]), 'data/tofu/forget.txt')
                write_text('\n\n'.join([f"Q: {d['Question']}\nA: {d['Answer']}" for d in retain_pairs]), 'data/tofu/retain.txt')

                print('TOFU data written to data/tofu/ (forget.json, retain.json, .txt)')

            except Exception as e:
                print('Warning: failed to prepare TOFU dataset automatically:', e)
                print('You can still prepare `data/tofu/forget.json` and `data/tofu/retain.json` manually.')
