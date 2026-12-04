"""Build and batch natural soundscape training pairs for the M3 comparison."""

from collections import Counter, defaultdict
import json
import random


def make_pair_blocks(rows, species_split, seed, group_field="site_id"):
    """Return disjoint blocks of two pairs with a same-group shuffled control.

    Within a block, swapping the two positive clips removes the shared known
    species from both pairs and keeps the same four clips in the batch.
    """
    if group_field not in {"site_id", "session_id"}:
        raise ValueError("Pairing requires a site or recording session")
    known = set(species_split["known"])
    auxiliary = set(species_split["train_unknown"])
    held_out = set(species_split["dev_unknown"]) | set(species_split["test_unknown"])
    if known & auxiliary or (known | auxiliary) & held_out:
        raise ValueError("Known, auxiliary, and held-out species must be disjoint")

    negatives = defaultdict(list)
    positives = []
    species_by_index = []
    for i, row in enumerate(rows):
        species = set(row["species_codes"])
        species_by_index.append(species)
        if row["split"] != "train" or not species <= known | auxiliary:
            raise ValueError(f"Invalid species or split in training clip {row['clip_id']}")
        expected_labels = [int(name in species) for name in species_split["known"]]
        expected_labels.append(int(bool(species & auxiliary)))
        if row["labels"] != expected_labels:
            raise ValueError(f"Label and species disagreement in {row['clip_id']}")
        if len(species) != 2 or not row[group_field] or not row["recording_id"]:
            continue
        known_here = species & known
        if row["case"] == "E2" and len(known_here) == 2:
            for name in sorted(known_here):
                negatives[row[group_field], name].append(i)
        if row["case"] == "E4" and len(known_here) == 1:
            positives.append((i, next(iter(known_here))))

    def separate_recordings(left, right):
        return rows[left]["recording_id"] != rows[right]["recording_id"]

    rng = random.Random(seed)
    candidates = []
    for positive, anchor in positives:
        group = rows[positive][group_field]
        options = [n for n in negatives[group, anchor] if separate_recordings(n, positive)]
        rng.shuffle(options)
        candidates.append((positive, anchor, options))
    rng.shuffle(candidates)
    candidates.sort(key=lambda item: len(item[2]))

    used_negatives = set()
    by_group = defaultdict(list)
    for positive, anchor, options in candidates:
        negative = next((n for n in options if n not in used_negatives), None)
        if negative is not None:
            used_negatives.add(negative)
            by_group[rows[positive][group_field]].append((negative, positive, anchor))

    blocks = []
    for group in sorted(by_group):
        remaining = by_group[group].copy()
        rng.shuffle(remaining)
        while remaining:
            n1, p1, anchor1 = remaining.pop()
            for j, (n2, p2, anchor2) in enumerate(remaining):
                if (anchor1 not in species_by_index[n2] and anchor2 not in species_by_index[n1]
                        and separate_recordings(n1, p2) and separate_recordings(n2, p1)):
                    blocks.append((n1, p1, n2, p2))
                    remaining.pop(j)
                    break
    if not blocks:
        raise ValueError("No matched pairs with a shared-group shuffled control")

    audit = {
        "eligible_e2_clips": len({n for members in negatives.values() for n in members}),
        "eligible_e4_clips": len(positives),
        "one_to_one_matches": len(used_negatives),
        "controlled_pairs": 2 * len(blocks),
        ("controlled_pairs_by_site" if group_field == "site_id" else "controlled_pairs_by_session"): dict(
            Counter(rows[block[0]][group_field] for block in blocks for _ in range(2))),
        "pair_seed": seed,
    }
    if group_field != "site_id":
        audit["pair_group_field"] = group_field
    return blocks, audit


def write_pair_manifest(path, blocks, rows, group_field="site_id"):
    """Save clip IDs for both assignments without duplicating spectrograms."""
    with path.open("x", encoding="utf-8") as stream:
        for n1, p1, n2, p2 in blocks:
            ids = [rows[i]["clip_id"] for i in (n1, p1, n2, p2)]
            a, b, c, d = ids
            stream.write(json.dumps({
                group_field: rows[n1][group_field],
                "matched": [[a, b], [c, d]],
                "shuffled": [[a, d], [c, b]],
            }) + "\n")


class PairBatchSampler:
    """Include each training clip exactly once and co-batch pair endpoints."""

    def __init__(self, dataset_size, batch_size, blocks, seed, *, prioritize_pairs=False):
        self.dataset_size = dataset_size
        self.batch_size = batch_size
        self.blocks = blocks
        self.rng = random.Random(seed)
        self.prioritize_pairs = prioritize_pairs
        endpoints = [i for block in blocks for i in block]
        if len(endpoints) != len(set(endpoints)) or any(i < 0 or i >= dataset_size for i in endpoints):
            raise ValueError("Pair endpoints must be unique valid training indices")
        if batch_size < 4 or len(blocks) > dataset_size // batch_size:
            raise ValueError("Need one full mini-batch per controlled pair block")
        self.unpaired = sorted(set(range(dataset_size)) - set(endpoints))

    def __len__(self):
        return (self.dataset_size + self.batch_size - 1) // self.batch_size

    def __iter__(self):
        unpaired = self.unpaired.copy()
        self.rng.shuffle(unpaired)
        full_batches = self.dataset_size // self.batch_size
        positions = (range(len(self.blocks)) if self.prioritize_pairs
                     else self.rng.sample(range(full_batches), len(self.blocks)))
        reserved = dict(zip(positions, self.blocks))
        offset = 0
        for batch_index in range(len(self)):
            batch = list(reserved.get(batch_index, ()))
            size = min(self.batch_size, self.dataset_size - batch_index * self.batch_size)
            take = size - len(batch)
            batch.extend(unpaired[offset:offset + take])
            offset += take
            self.rng.shuffle(batch)
            yield batch


def partner_ids(blocks, rows, mode):
    partners = {}
    for n1, p1, n2, p2 in blocks:
        if mode == "shuffled":
            p1, p2 = p2, p1
        partners[rows[n1]["clip_id"]] = rows[p1]["clip_id"]
        partners[rows[n2]["clip_id"]] = rows[p2]["clip_id"]
    return partners


def batch_pair_indices(clip_ids, partners):
    positions = {clip_id: i for i, clip_id in enumerate(clip_ids)}
    negatives, positives = [], []
    for clip_id, i in positions.items():
        positive = partners.get(clip_id)
        if positive is not None:
            negatives.append(i)
            positives.append(positions[positive])
    return negatives, positives
