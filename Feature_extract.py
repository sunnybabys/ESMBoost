import os
import csv
from transformers import EsmModel, EsmTokenizer
import torch


model_dir = "./esm2_t33_650M_UR50D"
device = "cuda" if torch.cuda.is_available() else "cpu"
torch_dtype = torch.float16 if torch.cuda.is_available() else torch.float32

os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")


model = EsmModel.from_pretrained(
    model_dir,
    local_files_only=True,
    torch_dtype=torch_dtype,
    low_cpu_mem_usage=True,
).to(device)
model.eval()

tokenizer = EsmTokenizer.from_pretrained(model_dir, local_files_only=True)
hidden_size = int(model.config.hidden_size)


MAX_LENGTH = 1024
BATCH_SIZE = 2
POOLING = "cls"
MODEL_NAME = os.path.basename(model_dir.rstrip("/\\"))

def read_fasta(path):
    items = []
    with open(path, "r", encoding="utf-8") as f:
        curr_id = None
        curr_seq = []
        for line in f:
            line = line.strip()
            if not line:
                continue
            if line.startswith(">"):
                if curr_id is not None:
                    items.append((curr_id, "".join(curr_seq)))
                curr_id = line[1:].strip()
                curr_seq = []
            else:
                curr_seq.append(line)
        if curr_id is not None:
            items.append((curr_id, "".join(curr_seq)))
    return items

def batch_iter(lst, n):
    for i in range(0, len(lst), n):
        yield lst[i:i+n]

def extract_cls_batch(seqs):
    inputs = tokenizer(seqs, return_tensors="pt", padding=True, truncation=True, max_length=MAX_LENGTH)
    sharded = hasattr(model, "hf_device_map") or hasattr(model, "device_map")
    if not sharded:
        inputs = {k: v.to(device) for k, v in inputs.items()}
    with torch.no_grad():
        outputs = model(**inputs)
    x = outputs.last_hidden_state[:, 0, :]
    return x.detach().cpu().numpy()

def process_file(fasta_path, kind, out_csv_path):
    records = read_fasta(fasta_path)
    os.makedirs(os.path.dirname(out_csv_path), exist_ok=True)
    header = ["id", "type", "seq_len", "model", "pooling"] + [f"f{i}" for i in range(hidden_size)]
    count = 0
    with open(out_csv_path, "w", newline="", encoding="utf-8") as wf:
        writer = csv.writer(wf)
        writer.writerow(header)
        for batch in batch_iter(records, BATCH_SIZE):
            ids = [r[0] for r in batch]
            seqs = [r[1] for r in batch]
            features = extract_cls_batch(seqs)
            for idx, feat in zip(range(len(ids)), features):
                row = [ids[idx], kind, len(seqs[idx]), MODEL_NAME, POOLING] + feat.tolist()
                writer.writerow(row)
                count += 1
    return count

if __name__ == "__main__":
    dataset_dir = os.path.join("Dataset 1")
    ligand_path = os.path.join(dataset_dir, "ligand sequence.txt")
    receptor_path = os.path.join(dataset_dir, "receptor sequence.txt")
    ligand_out = os.path.join(dataset_dir, f"ligand_features_{POOLING}_{MODEL_NAME}.csv")
    receptor_out = os.path.join(dataset_dir, f"receptor_features_{POOLING}_{MODEL_NAME}.csv")

    n_lig = process_file(ligand_path, "ligand", ligand_out)
    n_rec = process_file(receptor_path, "receptor", receptor_out)

    print(f"Model: {MODEL_NAME}, Device: {device}, Dimension: {hidden_size}")
    print(f"ligand sequence count: {n_lig}, Output: {ligand_out}")
    print(f"receptor sequence count: {n_rec}, Output: {receptor_out}")