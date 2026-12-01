# Fuzz Regression Inputs

Each subdirectory here holds crashing inputs that were found during libFuzzer runs
and **must remain fixed** — the CI replays every file here on every push.

## Directory layout

```
regression/
  fuzz_vocab/
    crash-<sha>.b64          ← base64-encoded binary input
  fuzz_tokenbin/
    crash-<sha>.b64
  fuzz_tokenizer/
    ...
  fuzz_checkpoint/
    ...
```

## Why `.b64` instead of raw binary?

Raw 4-byte binary blobs with null bytes cause problems with many diff/merge tools,
editors, and git line-ending normalisation.  Base64 avoids all of that while keeping
the file size tiny.

## How to add a new regression input

When a new crash appears in the `qa-fuzz` artifact (`crashes/<target>/crash-<sha>`):

```bash
# 1. Base64-encode the crash file
base64 crashes/fuzz_vocab/crash-<sha> > tests/fuzz/regression/fuzz_vocab/crash-<sha>.b64

# 2. Optionally append a header comment explaining the invariant violated:
#    # Crash: FUZZ INVARIANT VIOLATED fuzz_vocab.cpp:72: id >= 4
#    # Found: YYYY-MM-DD
#    <base64 content>

# 3. Commit, push, and confirm the regression replay step passes on CI
git add tests/fuzz/regression/
git commit -m "fuzz: add regression input for fuzz_vocab crash <sha>"
```

## Crashes committed so far

| File | Target | Invariant | Found |
|------|--------|-----------|-------|
| `fuzz_vocab/crash-67e47469796f67ca5f25316f2d6b88047fcdcbf2.b64` | fuzz_vocab | `id >= 4` (fuzz_vocab.cpp:72) | 2026-11-30 |
| `fuzz_tokenbin/crash-df827f8998ef8456e44deb649d4928b42e739478.b64` | fuzz_tokenbin | `info.vocab_size <= 65535u` (fuzz_tokenbin.cpp:85) | 2026-11-30 |
