"""Original loss and accuracy reductions."""
import torch
import math

def epoch(model, dataset, batch_size, criterion, use_bf16, optimizer=None):
    training = optimizer is not None
    model.train(training)
    device = dataset.data.device
    totals = torch.zeros(2, device=device, dtype=torch.float64)
    with torch.set_grad_enabled(training):
        for pixels, labels in dataset.batches(batch_size):
            if training:
                optimizer.zero_grad(set_to_none=True)
            with torch.autocast(device.type, dtype=torch.bfloat16, enabled=use_bf16):
                logits = model(pixels)
                loss = criterion(logits, labels)
            if training:
                loss.backward()
                optimizer.step()
            totals[0] += loss.detach() * len(labels)
            totals[1] += (logits.detach().argmax(1) == labels).sum()
    loss_sum, correct = totals.tolist()
    if not math.isfinite(loss_sum):
        raise ArithmeticError("Non-finite loss")
    return {"loss": loss_sum / len(dataset.labels), "correct": int(correct),
            "top1_pct": 100 * correct / len(dataset.labels), "n": len(dataset.labels)}
