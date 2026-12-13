import hashlib
import json
from pathlib import Path
from src.datasets import read_frame
from src.utils import save_json


def validate_submission(input_path,output_path,report_path):
    source=read_frame(input_path)
    answer=read_frame(output_path)
    assert list(answer.columns)==["chat_id","target_price"]
    assert answer.chat_id.is_unique and set(answer.chat_id)==set(source.chat_id)
    assert answer.target_price.ne("").all()
    merged=source.merge(answer,on="chat_id",validate="one_to_one")
    for row in merged.itertuples():
        assert row.target_price=="NONE" or any(row.target_price in m["text"] for m in json.loads(row.payload)),row.chat_id
    report=dict(rows=len(answer),nonempty=True,unique_ids=True,source_fragments=True,
                price_count=int(answer.target_price.ne("NONE").sum()),
                sha256=hashlib.sha256(Path(output_path).read_bytes()).hexdigest())
    save_json(report_path,report)
    return report
