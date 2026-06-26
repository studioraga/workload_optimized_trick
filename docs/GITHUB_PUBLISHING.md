# GitHub Publishing Guide

This guide turns the local folder into a clean GitHub repository.

## 1. Verify the source tree

Run:

```bash
./scripts/check_source_tree.sh
```

Expected result:

```text
OK: source tree is text-only.
```

## 2. Build CPU demos

```bash
make cpu
make run-cpu
```

## 3. Build CUDA demos on Node1

For RTX 5060 Ti / Blackwell:

```bash
source ~/.config/cuda-13.3.env
make gpu CUDA_ARCH=120
make run-gpu CUDA_ARCH=120
```

## 4. Create the Git repository

```bash
git init
git add .
git status --short
```

Review staged files. Build outputs should not appear.

Commit:

```bash
git commit -m "Initial CPU and CUDA bitmap optimization lab"
```

## 5. Create a GitHub repository

Create an empty GitHub repository, then connect it:

```bash
git branch -M main
git remote add origin git@github.com:<your-user>/<your-repo>.git
git push -u origin main
```

Replace:

```text
<your-user>
<your-repo>
```

with your real GitHub user or organization and repository name.

## 6. Suggested repository name

Good names:

```text
cpu-gpu-bitmap-optimization-lab
cuda-bitmap-occupancy-lab
workload-optimized-tricks-cpu-gpu
```

## 7. Suggested initial commit message

```text
Initial CPU and CUDA bitmap optimization lab

- Add CPU demos for high/low nibble masking, occupancy counting,
  sparse/dense path selection, allocator slot maps, and active-lane masks
- Add CUDA equivalents using one-thread-per-mask kernels
- Demonstrate CUDA intrinsics __popc, __ffs, and __ballot_sync
- Add CMake and Makefile build flows for CPU-only and CUDA builds
- Add install, optimization, program index, source audit, and publishing docs
- Exclude accidental binary artifact from the publishable source tree
```

## 8. Suggested README badges after publishing

After the repository exists, optional badges can be added manually:

```markdown
![Language](https://img.shields.io/badge/C%2B%2B-20-blue)
![CUDA](https://img.shields.io/badge/CUDA-13.x-green)
![Build](https://img.shields.io/badge/build-CMake-informational)
```

## 9. License note

No license has been selected automatically. Before public publishing, choose one intentionally.

Common options:

- MIT: permissive, simple.
- Apache-2.0: permissive with explicit patent terms.
- GPL-3.0: copyleft.
- No license: others can view but do not automatically receive reuse rights.
