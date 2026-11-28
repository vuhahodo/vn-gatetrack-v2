"""Fine-tune pretrained PARSeq-Tiny on VN plate crops."""
from __future__ import annotations

import argparse
import hashlib
import json
import random
from pathlib import Path

import cv2
import torch
from torch.nn import functional as F
from torch.utils.data import DataLoader, Dataset

from app.core.plate_geometry import prepare_ocr_payload
from app.core.vn_plate_rec import prepare_rec_image
from scripts.prepare_vnlp_manifest import parse_phmthanhlm, parse_topkek69

STEPS = 12
SIZE = (128, 32)


class PlateCrops(Dataset):
    def __init__(self, records, augment=False):
        self.records = records
        self.augment = augment

    def __len__(self):
        return len(self.records)

    def __getitem__(self, index):
        row = self.records[index]
        image = cv2.imread(row["image_path"])
        if image is None:
            raise FileNotFoundError(row["image_path"])
        if self.augment and random.random() < 0.35:
            image = cv2.convertScaleAbs(image, alpha=random.uniform(0.55, 1.3), beta=random.randint(0, 28))
            if random.random() < 0.5:
                image = cv2.GaussianBlur(image, (3, 3), random.uniform(0.4, 1.1))
        payload = prepare_ocr_payload(image, layout=row["layout"])
        return prepare_rec_image(payload["ocr_image"], SIZE, trim_margin=True), row["gt_text"]


class RecognitionHead(torch.nn.Module):
    def __init__(self, pretrained):
        super().__init__()
        self.model = pretrained.model
        self.bos = pretrained.tokenizer.bos_id

    def forward(self, images):
        memory = self.model.encode(images)
        context = images.new_full((images.shape[0], 1), self.bos, dtype=torch.long)
        queries = self.model.pos_queries[:, :STEPS].expand(images.shape[0], -1, -1)
        mask = images.new_ones((STEPS, STEPS), dtype=torch.bool).triu(1)
        predictions = []
        for i in range(STEPS):
            step = i + 1
            hidden = self.model.decode(context, memory, mask[:step, :step], tgt_query=queries[:, i:step])
            logits = self.model.head(hidden)
            predictions.append(logits)
            context = torch.cat((context, logits.argmax(-1)), dim=1)
        return torch.cat(predictions, dim=1)

    def teacher_forced(self, images, context):
        steps = context.shape[1]
        mask = images.new_ones((steps, steps), dtype=torch.bool).triu(1)
        hidden = self.model.decode(context, self.model.encode(images), mask, tgt_query_mask=mask)
        return self.model.head(hidden)


def compare_labels(model, loader, tokenizer):
    model.eval()
    correct = total = 0
    with torch.inference_mode():
        for images, labels in loader:
            logits = model(images.cuda())
            predictions, _ = tokenizer.decode(logits.softmax(-1))
            correct += sum(pred.upper() == label for pred, label in zip(predictions, labels))
            total += len(labels)
    return correct / total


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--parseq-source", type=Path, required=True, help="Local checkout of baudm/parseq")
    parser.add_argument("--phm-dir", type=Path, required=True)
    parser.add_argument("--topkek-dir", type=Path, required=True)
    parser.add_argument("--epochs", type=int, default=10)
    parser.add_argument("--output", type=Path, default=Path("models/vn_plate_rec"))
    args = parser.parse_args()

    torch.manual_seed(42)
    random.seed(42)
    cv2.setNumThreads(1)
    if not torch.cuda.is_available():
        parser.error("CUDA is required")
    pretrained = torch.hub.load(str(args.parseq_source), "parseq_tiny", source="local", pretrained=True)
    tokenizer = pretrained.tokenizer
    charset = "".join(tokenizer._itos[1:-2])
    model = RecognitionHead(pretrained).cuda()

    rows = parse_phmthanhlm(args.phm_dir) + parse_topkek69(args.topkek_dir)
    fit, val = [], []
    for row in rows:
        label = row["gt_text"]
        if row["split"] != "fit" or len(label) >= STEPS or not set(label) <= set(charset):
            continue
        digest = hashlib.sha256(row["identity_group"].encode("utf-8")).digest()
        (val if digest[0] < 39 else fit).append(row)
    if not fit or not val:
        parser.error("The datasets must supply usable, identity-disjoint OCR training and validation crops")

    train = DataLoader(PlateCrops(fit, augment=True), batch_size=64, shuffle=True, num_workers=2)
    validation = DataLoader(PlateCrops(val), batch_size=64, num_workers=2)
    args.output.mkdir(parents=True, exist_ok=True)
    optimizer = torch.optim.AdamW(model.parameters(), lr=6e-5)
    scaler = torch.amp.GradScaler("cuda")
    weights = torch.ones(len(charset) + 1, device="cuda")
    for char in "0D68":
        weights[charset.index(char) + 1] = 1.35
    baseline = compare_labels(model, validation, tokenizer)
    report = {"train_count": len(fit), "val_count": len(val), "pretrained_val_accuracy": baseline, "epochs": []}
    print(json.dumps(report), flush=True)
    best = -1.0
    for epoch in range(1, args.epochs + 1):
        model.train()
        epoch_loss = []
        for images, labels in train:
            images = images.cuda()
            encoded = tokenizer.encode(labels, images.device)
            context, targets = encoded[:, :-1], encoded[:, 1:]
            optimizer.zero_grad(set_to_none=True)
            with torch.autocast("cuda", dtype=torch.float16):
                logits = model.teacher_forced(images, context)
                loss = F.cross_entropy(logits.transpose(1, 2), targets, weights, ignore_index=tokenizer.pad_id)
            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            scaler.step(optimizer)
            scaler.update()
            epoch_loss.append(loss.detach())
        accuracy = compare_labels(model, validation, tokenizer)
        result = {"epoch": epoch, "val_accuracy": accuracy, "loss": float(torch.stack(epoch_loss).mean())}
        report["epochs"].append(result)
        print(json.dumps(result), flush=True)
        if accuracy > best:
            best = accuracy
            torch.save(model.state_dict(), args.output / "best_state.pt")
        (args.output / "training_metrics.json").write_text(json.dumps(report, indent=2) + "\n")

    model.load_state_dict(torch.load(args.output / "best_state.pt", weights_only=True))
    model.cpu().eval()
    torch.backends.mha.set_fastpath_enabled(False)
    example = torch.zeros(1, 3, SIZE[1], SIZE[0])
    with torch.no_grad():
        traced = torch.jit.trace(model, example)
        traced.save(str(args.output / "recognizer.pt"))
    metadata = {"charset": charset, "size": SIZE, "trim_margin": True}
    (args.output / "recognizer.json").write_text(json.dumps(metadata) + "\n")
    (args.output / "best_state.pt").unlink()


if __name__ == "__main__":
    main()
