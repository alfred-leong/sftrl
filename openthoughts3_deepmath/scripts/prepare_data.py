"""
Split OpenThoughts3-1.2M into SFT / validation / RL-or-OPD / extra, by question.

OpenThoughts3 has 1.2M rows but only 65,080 distinct questions (16 responses per math and
science question, ~34-62 per code question). Questions are assigned to one split each, so no
question is shared between validation, SFT and RL. Within each (domain, source) stratum, in a
seeded random order:

  validation  200 questions in total, split across strata by row share; one random response
              each                                                        -> data/validation/
  sft         400,000 rows in total, split across strata by row share: all responses of the
              next questions                                              -> data/sft/
  rl_or_opd   every remaining question, one random response each (~43K)   -> data/rl_or_opd/
  extra       every other row: the other responses of validation and rl_or_opd questions, and
              the leftover rows of the one question per stratum that SFT's exact row quota
              cuts                                                        -> data/extra_openthoughts/

Every original row is in exactly one output file. Rows keep the original columns plus
question_id (sha1 of the stripped question) and ot3_index (row in the original dataset); extra
rows also carry question_split, the split their question belongs to. sft.arrow and
validation.arrow are uncompressed Arrow IPC copies that SFT training memory-maps.

    python scripts/prepare_data.py
"""

import hashlib
import json
from collections import defaultdict
from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.parquet as pq

ROOT = Path(__file__).resolve().parent.parent
RAW = ROOT / "data" / "OpenThoughts3-1.2M" / "data"
SEED = 0
N_VALIDATION = 200  # questions (one row each)
N_SFT = 400_000  # rows

SPLITS = ["validation", "sft", "rl_or_opd", "extra"]
OUTPUTS = {
    "validation": ROOT / "data/validation/validation.parquet",
    "sft": ROOT / "data/sft/sft.parquet",
    "rl_or_opd": ROOT / "data/rl_or_opd/rl_or_opd.parquet",
    "extra": ROOT / "data/extra_openthoughts/extra_openthoughts.parquet",
}
ARROW_COPIES = {"sft": ROOT / "data/sft/sft.arrow", "validation": ROOT / "data/validation/validation.arrow"}


def largest_remainder(total: int, shares: dict) -> dict:
    """Integer quotas summing to `total`, proportional to `shares`."""
    raw = {k: total * v for k, v in shares.items()}
    quota = {k: int(np.floor(x)) for k, x in raw.items()}
    for k in sorted(raw, key=lambda k: raw[k] - quota[k], reverse=True)[: total - sum(quota.values())]:
        quota[k] += 1
    return quota


def load_metadata(files):
    """Per-row domain, source, question id, plus a check that every row is one user/assistant pair.
    Cached in data/ot3_question_ids.parquet (row index -> domain, source, question_id)."""
    cache = ROOT / "data" / "ot3_question_ids.parquet"
    if cache.exists():
        t = pq.read_table(cache)
        return tuple(np.array(t.column(c).to_pylist(), dtype=object) for c in ["domain", "source", "question_id"])
    domains, sources, qids = [], [], []
    for f in files:
        t = pq.read_table(f, columns=["domain", "source", "conversations"])
        conv = t.column("conversations")
        n_turns = pc.list_value_length(conv)
        assert pc.all(pc.equal(n_turns, 2)).as_py(), f"{f}: a row is not a single user/assistant pair"
        roles0 = pc.struct_field(pc.list_element(conv, 0), "from")
        roles1 = pc.struct_field(pc.list_element(conv, 1), "from")
        assert pc.all(pc.equal(roles0, "human")).as_py() and pc.all(pc.equal(roles1, "gpt")).as_py()
        questions = pc.struct_field(pc.list_element(conv, 0), "value").to_pylist()
        qids += [hashlib.sha1(q.strip().encode()).hexdigest()[:16] for q in questions]
        domains += t.column("domain").to_pylist()
        sources += t.column("source").to_pylist()
        print(f"read {f.name}", flush=True)
    pq.write_table(
        pa.table({"ot3_index": np.arange(len(qids)), "domain": domains, "source": sources, "question_id": qids}),
        cache,
    )
    return np.array(domains, dtype=object), np.array(sources, dtype=object), np.array(qids, dtype=object)


def main():
    files = sorted(RAW.glob("train-*.parquet"))
    assert len(files) == 120, f"expected 120 shards in {RAW}, found {len(files)}"
    domains, sources, qids = load_metadata(files)
    n_rows = len(qids)

    # Group rows by question; a question's stratum is its (domain, source).
    rows_of = defaultdict(list)
    for i, q in enumerate(qids):
        rows_of[q].append(i)
    mixed = sum(len({(domains[i], sources[i]) for i in rows}) > 1 for rows in rows_of.values())
    assert mixed == 0, f"{mixed} questions appear under more than one (domain, source)"
    questions_in = defaultdict(list)
    for q in sorted(rows_of):  # sorted -> deterministic before shuffling
        i = rows_of[q][0]
        questions_in[(domains[i], sources[i])].append(q)
    row_count = {s: sum(len(rows_of[q]) for q in qs) for s, qs in questions_in.items()}
    shares = {s: row_count[s] / n_rows for s in questions_in}
    quota_val = largest_remainder(N_VALIDATION, shares)
    quota_sft = largest_remainder(N_SFT, shares)

    rng = np.random.default_rng(SEED)
    code = {name: i for i, name in enumerate(SPLITS)}
    split = np.full(n_rows, -1, dtype=np.int8)  # output file of each row
    question_split = np.full(n_rows, -1, dtype=np.int8)  # split of the row's question
    partial = []
    summary = {"seed": SEED, "rows": n_rows, "questions": len(rows_of), "strata": {}}

    def one_row_per_question(questions, name):
        for q in questions:
            rows = rows_of[q]
            keep = rows[rng.integers(len(rows))]
            for i in rows:
                split[i] = code[name] if i == keep else code["extra"]
                question_split[i] = code[name]

    for s in sorted(questions_in):
        qs = [questions_in[s][i] for i in rng.permutation(len(questions_in[s]))]
        one_row_per_question(qs[: quota_val[s]], "validation")
        pos = quota_val[s]

        sft_rows, n_sft_q = 0, 0
        while sft_rows < quota_sft[s]:
            assert pos < len(qs), f"stratum {s}: not enough rows for the SFT quota"
            rows = rows_of[qs[pos]]
            take = min(len(rows), quota_sft[s] - sft_rows)
            split[rows[:take]] = code["sft"]
            split[rows[take:]] = code["extra"]
            question_split[rows] = code["sft"]
            if take < len(rows):
                partial.append({"question_id": qs[pos], "stratum": list(s), "sft_rows": take, "extra_rows": len(rows) - take})
            sft_rows += take
            n_sft_q += 1
            pos += 1

        one_row_per_question(qs[pos:], "rl_or_opd")
        summary["strata"]["/".join(s)] = {
            "rows": row_count[s],
            "questions": len(qs),
            "row_share": shares[s],
            "validation_questions": quota_val[s],
            "sft_rows": sft_rows,
            "sft_questions": n_sft_q,
            "rl_or_opd_questions": len(qs) - pos,
        }
    assert (split >= 0).all() and (question_split >= 0).all()

    # Write each split, streaming shard by shard.
    for p in OUTPUTS.values():
        p.parent.mkdir(parents=True, exist_ok=True)
    names = np.array(SPLITS, dtype=object)
    writers = {}
    offset = 0
    for f in files:
        t = pq.read_table(f)
        n = t.num_rows
        t = t.append_column("question_id", pa.array(qids[offset : offset + n], pa.string()))
        t = t.append_column("ot3_index", pa.array(np.arange(offset, offset + n), pa.int64()))
        for name, out in OUTPUTS.items():
            mask = split[offset : offset + n] == code[name]
            part = t.filter(pa.array(mask))
            if part.num_rows == 0:
                continue
            if name == "extra":
                qsplit = names[question_split[offset : offset + n][mask]]
                part = part.append_column("question_split", pa.array(qsplit.tolist(), pa.string()))
            if name not in writers:
                writers[name] = pq.ParquetWriter(out, part.schema, compression="zstd")
            writers[name].write_table(part, row_group_size=1000)
        offset += n
        print(f"wrote {f.name}", flush=True)
    for w in writers.values():
        w.close()

    for name, out in ARROW_COPIES.items():
        t = pq.read_table(OUTPUTS[name])
        with pa.OSFile(str(out), "wb") as sink, pa.ipc.new_file(sink, t.schema) as writer:
            writer.write_table(t, max_chunksize=1000)
        print(f"wrote {out}")

    summary["file_rows"] = {name: int((split == code[name]).sum()) for name in SPLITS}
    summary["questions_per_split"] = {
        name: len({qids[i] for i in np.flatnonzero(question_split == code[name])}) for name in SPLITS[:3]
    }
    summary["partial_sft_questions"] = partial
    assert summary["file_rows"]["validation"] == N_VALIDATION and summary["file_rows"]["sft"] == N_SFT
    assert sum(summary["file_rows"].values()) == n_rows
    (ROOT / "data" / "split_summary.json").write_text(json.dumps(summary, indent=1))
    print(json.dumps({k: summary[k] for k in ["file_rows", "questions_per_split"]}, indent=1))


if __name__ == "__main__":
    main()
