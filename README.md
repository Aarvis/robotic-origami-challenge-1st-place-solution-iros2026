# Towards Folding a Paper Airplane with Dexterous Robotic Hands

**DUM-E · Independent first-place solution · IROS 2026 Robotic Origami Challenge**

I developed this implementation to train a bimanual paper-airplane folding policy from robot demonstrations, camera observations, and fingertip tactile information. DUM-E placed first among 14 finalist teams with 50/100, reaching three of the five scored folding stages. The complete paper-airplane benchmark remains unfinished.

This repository is the starting point for the solution. It contains the original dataset-conversion script and connects the separate annotation, perception, representation-learning, policy-training, and inference repositories. The [technical blog](https://aarvis.github.io/robotic-origami-iros2026/) explains the experiments, observations, and decisions. This README explains what to open, what to run, and how the resulting files move between components.

**Author:** [Aakash Arul Mozhi Nambi](https://aarvis.github.io/) · **Contact:** [aakashjarvis1@gmail.com](mailto:aakashjarvis1@gmail.com) · [GitHub](https://github.com/Aarvis) · [Hugging Face](https://huggingface.co/aarvis)

## Start here

| What you want to do | Open first | Continue with |
| --- | --- | --- |
| Understand the implementation and research journey | [Technical blog](https://aarvis.github.io/robotic-origami-iros2026/) | [Overall workflow](#overall-workflow) and [repository map](#repository-map) below |
| Run the final policy with released weights | [Final-policy quickstart](#final-policy-quickstart) | The Phase 3 inference repository; the full training pipeline is unnecessary for this path |
| Convert the organizer dataset into episode files | [Dataset preparation](#1-download-and-convert-the-demonstrations) | The unchanged script included here |
| Rebuild annotations and the experimental planner | [Annotation](#2-label-reference-episodes-with-frameline) | OOI, DTW transfer, reached-state histories, and planner training |
| Train the tactile encoder | [Tactile training](#6-train-the-tactile-encoder) | The tactile repository and its PyTorch-to-JAX conversion |
| Train an action policy | [Targets](#7-choose-and-construct-policy-targets) | [OpenPI training](#8-train-the-policy-with-openpi), then inference |

For the final policy, start with inference. To reproduce the research pipeline, follow stages 1–9 in order, taking the optional planner and spline branches only when needed. Each linked component README provides its detailed configuration and internal code reference.

## Overall workflow

```mermaid
flowchart TD
    D[Organizer LeRobot demonstrations] --> C[This repo: convert into episodes]
    C --> EP[Videos, numeric arrays, timestamps and metadata]
    EP --> FL[FrameLine: manual checkpoint labels]
    EP --> OOI[OOI model: paper crops]
    FL --> DTW[Coarse DTW plus boundary refinement]
    OOI --> DTW
    EP --> DTW
    DTW --> LABELS[Transferred checkpoint labels]
    EP --> STATE[Reached-state splines and past-frame lookups]
    STATE --> PL[Checkpoint and progress planner]
    LABELS --> PL
    OOI --> PL
    EP --> TACT[Tactile encoder training]
    TACT --> TOK[40 tactile tokens of width 2048]
    EP --> CHUNK[State-relative direct action targets]
    EP --> SPLINE[Action splines and local spline targets]
    PL --> EXP[Planner-conditioned policy experiments]
    TOK --> EXP
    SPLINE --> EXP
    CHUNK --> EXP
    TOK --> FINAL[Phase 3 mixed-speed policy training]
    CHUNK --> FINAL
    FINAL --> INF[Final H25 inference: planner disabled]
```

The final policy used direct action chunks with tactile-image conditioning and no active checkpoint planner. The planner and spline branches document earlier experiments. A reached-state spline describes measured robot motion for history selection; an action spline describes recorded joint commands for policy supervision. They serve different purposes.

## What is included here

| File | Purpose |
| --- | --- |
| [process_lerobot_origami_dataset.py](process_lerobot_origami_dataset.py) | Unchanged copy of the original season-to-episode dataset converter |
| [requirements.txt](requirements.txt) | Lightweight dependencies for that converter only |
| [.gitignore](.gitignore) | Keeps local clones, datasets, weights, generated outputs, and caches out of this repository |
| This README | Project overview, component links, reading order, commands, and data handoffs |

The other implementations remain in their own Git repositories. They are connected through the directory layout, the configuration paths, and the artifact contracts below. Cloning a component does not automatically configure it or download its weights.

## Repository map

The commits below identify the source snapshots inspected on December 19, 2026. They are a reproducible source reference, not a claim that every historical evaluation used that exact commit or an identical configuration.

| Component | Repository and guide | Branch | Inspected commit | Role |
| --- | --- | --- | --- | --- |
| Manual annotation | [PhaseSpline / FrameLine](https://github.com/Aarvis/PhaseSpline/tree/main/Video-Frames-Timeline-Viewer) | `main` | `369c1865b9d3b2f7f4c91fdac6c9da4f6cabd14f` | Mark checkpoint/transition boundaries and progress |
| Paper localization | [RO-OOI-224](https://github.com/Aarvis/RO-OOI-224) | `main` | `175c9eeb9d7986ef4ea320a685fca14b583f8b96` | Train the cropper and export paper crops |
| Standalone DTW | [RO-DTW-Transfer](https://github.com/Aarvis/RO-DTW-Transfer) | `main` | `3693d7267bd0e4f66464105b38abedf42ce6ab7f` | Shared multi-reference DTW engine and older standalone/sample workflows |
| Checkpoint planner | [RO-checkpoint-planner](https://github.com/Aarvis/RO-checkpoint-planner) | `main` | `559e1184d9d6b182af21f319e4b6866657401909` | Competition DTW workflow, patch features, histories, planner training and export |
| Tactile encoder | [RO-FTP-Tactile-Prefix-Encoder](https://github.com/Aarvis/RO-FTP-Tactile-Prefix-Encoder) | `main` | `6b91bdffa8a5b416cb0c86503dafd8ef4496b237` | Train the tactile representation and convert it for OpenPI |
| Spline construction | [RO-spline-constructor](https://github.com/Aarvis/RO-spline-constructor) | `main` | `e3d95f47d743637c6171f99d56e9c2e0fc25710f` | Reached-state splines, action splines, and local targets |
| Policy training | [RO-openpi](https://github.com/Aarvis/RO-openpi/tree/with_val) | **`with_val`** | `98fef687e34639e00d9e605156b8c93d6c52054a` | Conditioning adapters, target loaders, shards, normalization, and policy training |
| Final inference | [Phase 3 inference](https://github.com/Aarvis/RO-Inference-Comp-Action-Chunk-Planner-Raw-Phase-3) | `main` | `266c62810d76a7b141f3431e901acc44a2ac71c8` | Final H25 policy serving, bundle verification, and dataset replay |

Use `with_val` for the complete later OpenPI implementation, including Phase 3. `with_val_remote_comp_chunk` is an earlier competition action-chunk branch and does not contain the Phase 3 configuration.

## Clone layout and environments

Run the following from this solution repository's root. Unless a block is marked PowerShell, commands use Bash on Linux or WSL. Set `SOLUTION_ROOT` again when opening a new terminal.

```bash
export SOLUTION_ROOT="$(pwd)"
mkdir -p repos data artifacts outputs configs/local

git clone --branch main https://github.com/Aarvis/PhaseSpline.git repos/PhaseSpline
git clone --branch main https://github.com/Aarvis/RO-OOI-224.git repos/OOI_Zoom_Module
git clone --branch main https://github.com/Aarvis/RO-DTW-Transfer.git repos/DTW_Labelling
git clone --branch main https://github.com/Aarvis/RO-checkpoint-planner.git repos/checkpoint-planner
git clone --branch main https://github.com/Aarvis/RO-FTP-Tactile-Prefix-Encoder.git repos/ftp-tactile-prefix-encoder
git clone --branch main https://github.com/Aarvis/RO-spline-constructor.git repos/spline-constructor
git clone --branch with_val https://github.com/Aarvis/RO-openpi.git repos/openpi
git clone --branch main https://github.com/Aarvis/RO-Inference-Comp-Action-Chunk-Planner-Raw-Phase-3.git repos/final-inference
```

For final inference alone, clone only `repos/final-inference`. The other clones support rebuilding or exploring the solution. For the exact inspected source, check out the corresponding full commit from the table after cloning; branch tips can move. For example:

```bash
git -C "$SOLUTION_ROOT/repos/openpi" checkout --detach 98fef687e34639e00d9e605156b8c93d6c52054a
```

```text
solution/
  process_lerobot_origami_dataset.py
  repos/                 # separate component clones; ignored here
    PhaseSpline/Video-Frames-Timeline-Viewer/
    OOI_Zoom_Module/
    DTW_Labelling/
    checkpoint-planner/
    ftp-tactile-prefix-encoder/
    spline-constructor/
    openpi/
    final-inference/
  configs/local/         # your edited YAML copies; ignored here
  data/source/           # organizer season folders
  data/processed/        # episode-centric export
  artifacts/             # model downloads and trained modules
  outputs/               # training, replay, and diagnostic outputs
```

Use a separate environment for each component where its requirements differ. The converter needs Python, NumPy, pandas, PyArrow, tqdm, and FFmpeg. FrameLine uses Node/npm. OOI, DTW, and planner processing need their PyTorch/DINO environment. Tactile conversion also needs its JAX dependencies. OpenPI uses its own `pyproject.toml` and `uv.lock`. The final inference repo provides a Docker setup that combines its required runtimes. The root `requirements.txt` does not install the GPU training stack.

Before running a copied config, replace its original `E:/...` paths with absolute paths in your clone layout. YAML values such as `$SOLUTION_ROOT` are not automatically expanded by every loader; write the actual path unless that component explicitly supports environment expansion.

## Datasets and weights

| Artifact | Link / status | Used by |
| --- | --- | --- |
| Organizer demonstrations and schema | [SharpaIT/Robotic_Origami_Challenge](https://huggingface.co/datasets/SharpaIT/Robotic_Origami_Challenge) | Dataset conversion and all downstream reconstruction |
| Upstream FTP-1 checkpoint | [MJJJJ1064/ftp1_v0426_50kstep](https://huggingface.co/MJJJJ1064/ftp1_v0426_50kstep) | Tactile frontend initialization |
| SharpaWave tokenizer file | [`hpt_tokenizer/SharpaWave_image_224_224_3.safetensors`](https://huggingface.co/MJJJJ1064/ftp1_v0426_50kstep/tree/main/hpt_tokenizer) | Frozen three-layer image frontend; not the full FTP-1 policy |
| DINOv3 small visual backbone | [facebook/dinov3-vits16plus-pretrain-lvd1689m](https://huggingface.co/facebook/dinov3-vits16plus-pretrain-lvd1689m) | OOI and planner patch features in the corresponding configs |
| DINOv3 large DTW backbone | [facebook/dinov3-vith16plus-pretrain-lvd1689m](https://huggingface.co/facebook/dinov3-vith16plus-pretrain-lvd1689m) | The documented competition DTW feature configuration |
| Base π₀.₅ | [Upstream OpenPI model and setup instructions](https://github.com/Physical-Intelligence/openpi) | Initial policy weights where selected by the recipe |
| Origami-trained final policy | **Exact Hugging Face URL and revision to be added by the author** | Final inference; do not substitute an upstream π₀.₅ base checkpoint |
| Origami-trained tactile, OOI, planner, and adapter weights | **Release URLs and revisions to be added by the author** | Skip module training when reproducing a matching released configuration |
| Processed episodes, labels, and optional training shards | **Release URLs and revisions to be added by the author, where provided** | Otherwise rebuild using the workflow below |

The author's Origami artifact URLs will be inserted here when supplied. These entries are not a statement that the weights do not exist. Upstream weights and the organizer dataset are separate from the trained Origami artifacts.

The public dataset lists 682 episodes over 51 recording sessions at 30 Hz. The marked-paper competition collection used in the experiments contained 610 episodes, including 76 manual references and 534 transfer targets. Downloading the current entire public release does not automatically reconstruct that exact selected collection. Preserve the dataset revision, episode selection, annotation files, and splits when reproducing an experiment.

## Final-policy quickstart

**Open first:** [Phase 3 inference README](https://github.com/Aarvis/RO-Inference-Comp-Action-Chunk-Planner-Raw-Phase-3#readme). For the container/network protocol, continue to [ORGANIZER_RUN.md](https://github.com/Aarvis/RO-Inference-Comp-Action-Chunk-Planner-Raw-Phase-3/blob/main/ORGANIZER_RUN.md).

The final bundle expects 25 absolute 65D joint commands, camera observations, robot state/numeric tactile inputs, and the tactile-image encoder. The planner is disabled. Raw tactile images are optional; the deformation stream and availability handling support the deformation-only path.

1. Obtain the exact final trained policy, tokenizer, matching normalization assets, and release revision from the artifact table once populated.
2. Populate the inference bundle. The checked-in config resolves these paths relative to its own location:

   ```text
   repos/final-inference/model_bundle/
     bundle.yaml
     configs/openpi_comp_action_chunk_runtime.yaml
     assets/paligemma_tokenizer.model
     weights/openpi/pi05_origami_comp_action_chunk_phase3/
       params/
       assets/competition_paper_reprocessed_origami_comp_action_chunk_phase3/norm_stats.json
   ```

3. Follow the inference repo's environment or Docker guide. Its vendored OpenPI source is part of the inference contract; using an arbitrary separate OpenPI checkout can change restore behavior.
4. Check the structure before loading heavyweight models:

   ```bash
   cd "$SOLUTION_ROOT/repos/final-inference"
   export ORIGAMI_SPEED=1
   python scripts/verify_phase3_runtime_contract.py
   python scripts/verify_comp_action_chunk_bundle.py --bundle-root model_bundle --allow-missing-model-files
   ```

   `--allow-missing-model-files` is a layout check while assembling the bundle. It does not mean that inference is ready. After all assets are present, repeat without that flag:

   ```bash
   python scripts/verify_comp_action_chunk_bundle.py --bundle-root model_bundle
   ```

5. Validate a small episode selection, then replay it:

   ```bash
   python run_dataset_replay.py --bundle-root model_bundle \
     --dataset-root "$SOLUTION_ROOT/data/processed" \
     --max-episodes 1 --max-total-samples 5 --dry-run

   python run_dataset_replay.py --bundle-root model_bundle \
     --dataset-root "$SOLUTION_ROOT/data/processed" \
     --output-dir "$SOLUTION_ROOT/outputs/final-policy-replay" \
     --max-episodes 1 --max-total-samples 5 \
     --tactile-modes deform_only --skip-training-loss --skip-warmup-training-loss
   ```

   The first command validates/counts inputs without loading the models. The second performs inference in the configured GPU environment. Omit the two loss-skip flags only when you also want the matching training-style loss computation. Use `deform_plus_raw` only for episodes with a valid raw stream.

6. With an appropriate Zenoh router and session configured, the direct server entry point is:

   ```bash
   python serve_origami_comp_action_chunk_policy.py --bundle-root model_bundle \
     --endpoint tcp/127.0.0.1:7447 --session-id origami-local-test
   ```

   This starts the policy endpoint. It does not by itself provide robot hardware or the organizer's robot-side execution loop. Use the linked Docker guide for its router, GPU, and participant-protocol commands.

`ORIGAMI_SPEED` must be exactly `1` or `2` for this endpoint. Training also included stride-3 examples, but runtime speed `3` is rejected by this bundle. The returned horizon remains 25. The server fixes the speed prompt; a client prompt does not override it. Do not enable the planner for this Phase 3 contract.

## 1. Download and convert the demonstrations

**Open first:** [Organizer dataset card](https://huggingface.co/datasets/SharpaIT/Robotic_Origami_Challenge), then the local [converter](process_lerobot_origami_dataset.py).

Create a lightweight environment for conversion:

```bash
cd "$SOLUTION_ROOT"
python -m venv .venv-data
source .venv-data/bin/activate
python -m pip install -r requirements.txt
ffmpeg -version
ffprobe -version
```

Download the desired organizer seasons separately. One Python download option is:

```bash
python -m pip install huggingface_hub
python -c "from huggingface_hub import snapshot_download; snapshot_download(repo_id='SharpaIT/Robotic_Origami_Challenge', repo_type='dataset', local_dir='data/source')"
```

This downloads the dataset repository; it does not restrict the download to two episodes. To start smaller, select seasons/files using the dataset card's download instructions. The converter's source root must contain the `season_*` directories with their `lerobot3.0/meta/info.json` files, not a single Parquet file or an already processed `episodes/` directory.

The script takes CLI arguments and has **no YAML config file**. Start with a two-episode export:

```bash
python process_lerobot_origami_dataset.py --help
python process_lerobot_origami_dataset.py \
  --source-root "$SOLUTION_ROOT/data/source" \
  --output-root "$SOLUTION_ROOT/data/processed" \
  --num-episodes 2 --sampling-strategy uniform_seasons --seed 42 \
  --video-codec h264 --num-workers 1
```

PowerShell equivalent, from this repository root:

```powershell
$solutionRoot = (Get-Location).Path
python process_lerobot_origami_dataset.py `
  --source-root "$solutionRoot\data\source" `
  --output-root "$solutionRoot\data\processed" `
  --num-episodes 2 --sampling-strategy uniform_seasons --seed 42 `
  --video-codec h264 --num-workers 1
```

On Windows, create/activate the converter environment with `python -m venv .venv-data` and `.\.venv-data\Scripts\Activate.ps1`; install FFmpeg/ffprobe separately and make them available on PATH.

For the intended full selection, omit `--num-episodes`. Other useful flags are `--selected-head-left-folder`, `--split episode_random`, `--val-ratio`, `--test-ratio`, `--num-workers`, and `--overwrite`. The default codec is stream-copy; explicitly choosing `h264` re-encodes for browser compatibility. Existing complete episodes are skipped unless overwrite is selected.

The minimum episode contract is:

```text
data/processed/
  episodes/<episode_uid>/
    meta.json
    videos/
      head_left.mp4
      head_right.mp4
      wrist_left.mp4
      wrist_right.mp4
      tactile_deform.mp4
      tactile_raw.mp4
    arrays/
      state_65d.npy
      action_65d.npy
      joint_torque_65d.npy
      tactile_60d.npy
      timestamps.npy
      frame_index.npy
      episode_index.npy
      task_index.npy
    labels/checkpoints.json
  metadata/episodes.parquet
```

Tactile streams depend on source availability. Check their actual files rather than assuming a schema entry means a valid recording. Initial checkpoint JSON can be an empty template; conversion does not create manual annotations. Joint torque is exported for completeness, but was not used as a policy input. Numeric tactile values are ten fingertips × six values, `Fx, Fy, Fz, τx, τy, τz`.

**Before continuing:** open a converted video, compare its length to the arrays and timestamps, and confirm that all views refer to the same source frames. Conversion preserves the temporal basis used by annotation and training.

## 2. Label reference episodes with FrameLine

**Open first:** [FrameLine README](https://github.com/Aarvis/PhaseSpline/tree/main/Video-Frames-Timeline-Viewer).

Requires Node >=22.13.0, npm, and FFmpeg/ffprobe. In its own directory:

```bash
cd "$SOLUTION_ROOT/repos/PhaseSpline/Video-Frames-Timeline-Viewer"
npm ci
export FRAMELINE_ROBOT_ORIGAMI_DATASET_ROOT="$SOLUTION_ROOT/data/processed"
npm run dev
```

Open `http://localhost:3000` in Chrome. Use the Origami catalog or open `videos/head_left.mp4` manually. Load the appropriate ordered labels, mark action/progress and transition segments, edit progress where necessary, and save the result under that episode's `labels/checkpoints.json`.

The UI uses source-frame positions and exclusive segment ends. Match the correct video, frame count, and label vocabulary. Marked-paper and early plain-paper folding sequences have different checkpoints. FrameLine annotations are inputs to DTW; the viewer does not itself run label transfer or train a planner.

Paper bounding boxes are a separate annotation task. OOI training additionally needs the CVAT box annotations/layout described in its repository. Temporal checkpoint JSON does not replace those boxes.

## 3. Train or apply the paper cropper

**Open first:** [OOI cropper README](https://github.com/Aarvis/RO-OOI-224).

Use its PyTorch environment and `requirements.txt`. Prepare sample mappings from synchronized camera videos plus CVAT annotations using `scripts/prepare_224_latest_inference_ooi.py`, or the older mapping tool if your folder layout matches that workflow. Check `--help` before selecting the preparation path.

```bash
cd "$SOLUTION_ROOT/repos/OOI_Zoom_Module"
cp configs/train_224_latest_inference_ooi.yaml "$SOLUTION_ROOT/configs/local/ooi-train.yaml"
```

Edit that copy's output directory, train/validation sample JSON paths, model cache, image size, frame selection, batch size, and worker settings. Then:

```bash
python ooi_zoom/train.py --config "$SOLUTION_ROOT/configs/local/ooi-train.yaml" --scan-only
python ooi_zoom/train.py --config "$SOLUTION_ROOT/configs/local/ooi-train.yaml"
```

After choosing a trained checkpoint, validate the export selection and write crops. Replace `/absolute/path/to/best.pt` with your checkpoint:

```bash
python scripts/export_ooi_videos_for_competition_dataset.py \
  --config "$SOLUTION_ROOT/configs/local/ooi-train.yaml" \
  --checkpoint /absolute/path/to/best.pt \
  --dataset-root "$SOLUTION_ROOT/data/processed" --dry-run

python scripts/export_ooi_videos_for_competition_dataset.py \
  --config "$SOLUTION_ROOT/configs/local/ooi-train.yaml" \
  --checkpoint /absolute/path/to/best.pt \
  --dataset-root "$SOLUTION_ROOT/data/processed"
```

**Handoff:** `videos/ooi.mp4` and `labels/ooi_inference_boxes.json` for each episode. The crop coordinates belong to head-left; the wrist views provide context. Match the chosen checkpoint's 224- or 480-pixel model contract rather than mixing resolutions from different experiments.

## 4. Transfer labels with coarse DTW and refinement

**Open first:** [Planner DTW workflow](https://github.com/Aarvis/RO-checkpoint-planner/tree/main/dtw_transfer). The [standalone DTW repository](https://github.com/Aarvis/RO-DTW-Transfer) preserves the shared engine and separate standalone/sample workflow.

There are two related implementations. The current competition wrapper contains `LocalDTWHelpers` and imports the adjacent sampled wrapper for episode/label utilities. The older sampled workflow imports the external shared engine through `paths.dtw_labelling_script`. Do not assume that both entry points have identical dependencies or run both transfers over the same labels.

For the competition episode layout:

```bash
cd "$SOLUTION_ROOT/repos/checkpoint-planner"
cp dtw_transfer/configs/multidtw_vith_stride10_competition_dataset.yaml \
  "$SOLUTION_ROOT/configs/local/dtw-competition.yaml"
```

Edit `paths.dataset_root`, `paths.sampled_transfer_script`, DINO/cache paths, output/debug directories, and episode selection. `paths.sampled_transfer_script` must resolve to this clone's `dtw_transfer/transfer_labels_from_sampled_dataset.py`. Review modality weights, coarse stride, match selection, refinement settings, and skip/overwrite behavior in the copied config.

```bash
python dtw_transfer/multi_transfer_labels_from_competition_dataset.py \
  --config "$SOLUTION_ROOT/configs/local/dtw-competition.yaml" --stage validate
python dtw_transfer/multi_transfer_labels_from_competition_dataset.py \
  --config "$SOLUTION_ROOT/configs/local/dtw-competition.yaml" --stage precompute
python dtw_transfer/multi_transfer_labels_from_competition_dataset.py \
  --config "$SOLUTION_ROOT/configs/local/dtw-competition.yaml" --stage transfer
```

For the older sampled route, also set `paths.dtw_labelling_script` in its config to `repos/DTW_Labelling/multi_reference_dtw_label_transfer.py`. The standalone engine has its own `--config` entry point and different source-folder expectations; follow its README when choosing that route.

**Handoff:** `labels/transfer_checkpoints.json`, feature caches, match scores, and transfer diagnostics. Keep manual references distinguishable from transferred labels. Inspect transferred boundaries on videos, including retries and pauses, before using them as planner supervision. Current config values can differ from those explained for a historical run in the blog.

## 5. Build histories and train the checkpoint planner

**Open first:** [Checkpoint planner README](https://github.com/Aarvis/RO-checkpoint-planner). This stage is for planner-conditioned experiments; the final Phase 3 policy does not require planner exports.

First build reached-state splines using measured robot states:

```bash
cd "$SOLUTION_ROOT/repos/spline-constructor"
cp config_global_reached_state_splines.yaml "$SOLUTION_ROOT/configs/local/reached-state-splines.yaml"
# Edit dataset_root, output paths, selection, tolerance, spacing, and worker settings.
python create_global_reached_state_splines.py --config "$SOLUTION_ROOT/configs/local/reached-state-splines.yaml"
```

In the planner clone, copy and edit the following configs. Use absolute paths to the processed dataset, reached-state NPZ, DINO weights, labels, and each stage's output. Configs can be restricted to a small smoke-test selection; choose your full selection explicitly.

| Config under `repos/checkpoint-planner/` | Main settings to connect |
| --- | --- |
| `checkpoint-planner-dataset-processor/config_past_span_frame_indices.yaml` | Dataset root, reached-state spline filename, output lookup filename, frame/span offsets |
| `generate_embeddings/configs/dinov3_vits16plus_patch_tokens_all_frames.yaml` | Dataset/model paths, camera/crop modalities, feature output subdirectory, selection |
| `trainer/configs/build_dataset_224_headleft_tactile_distill.yaml` | Dataset root, lookup basename, embedding paths, label priority, split, history assignment |
| `trainer/configs/train_checkpoint_planner_224_headleft_tactile_distill.yaml` | Manifest root, output directory, model dimensions, history length, losses, GPU/batch budget |
| `trainer/configs/export_checkpoint_planner_vla_rollout_features_224_headleft_tactile.yaml` | Trained checkpoint, manifests, export directory, history and route/value selection |
| `openpi-adapter-pretrainer/configs/pretrain_openpi_planner_adapter.yaml` | Completed rollout exports and adapter output |

Create these local copies, then edit each one using the settings in the table before running the next block:

```bash
cd "$SOLUTION_ROOT/repos/checkpoint-planner"
cp checkpoint-planner-dataset-processor/config_past_span_frame_indices.yaml "$SOLUTION_ROOT/configs/local/planner-history.yaml"
cp generate_embeddings/configs/dinov3_vits16plus_patch_tokens_all_frames.yaml "$SOLUTION_ROOT/configs/local/planner-embeddings.yaml"
cp trainer/configs/build_dataset_224_headleft_tactile_distill.yaml "$SOLUTION_ROOT/configs/local/planner-dataset.yaml"
cp trainer/configs/train_checkpoint_planner_224_headleft_tactile_distill.yaml "$SOLUTION_ROOT/configs/local/planner-train.yaml"
cp trainer/configs/export_checkpoint_planner_vla_rollout_features_224_headleft_tactile.yaml "$SOLUTION_ROOT/configs/local/planner-export.yaml"
cp openpi-adapter-pretrainer/configs/pretrain_openpi_planner_adapter.yaml "$SOLUTION_ROOT/configs/local/planner-adapter.yaml"
```

Run the preparation and training stages with those edited configs:

```bash
cd "$SOLUTION_ROOT/repos/checkpoint-planner"
python checkpoint-planner-dataset-processor/build_past_span_frame_indices.py --config "$SOLUTION_ROOT/configs/local/planner-history.yaml"
python generate_embeddings/generate_checkpoint_planner_patch_embeddings.py --config "$SOLUTION_ROOT/configs/local/planner-embeddings.yaml" --validate-only
python generate_embeddings/generate_checkpoint_planner_patch_embeddings.py --config "$SOLUTION_ROOT/configs/local/planner-embeddings.yaml"
python trainer/build_checkpoint_planner_dataset.py --config "$SOLUTION_ROOT/configs/local/planner-dataset.yaml" --validate-only
python trainer/build_checkpoint_planner_dataset.py --config "$SOLUTION_ROOT/configs/local/planner-dataset.yaml"
python trainer/train_checkpoint_planner.py --config "$SOLUTION_ROOT/configs/local/planner-train.yaml" --validate-only
torchrun --nproc_per_node=8 trainer/train_checkpoint_planner.py --config "$SOLUTION_ROOT/configs/local/planner-train.yaml"
```

The last command is an eight-GPU example. Match the launcher and training config to your available hardware. Inspect the train/validation manifests and episode separation before training. Validate the trained checkpoint with the `validation/` tools in that repo, then export:

```bash
python trainer/export_checkpoint_planner_vla_rollout_features.py --config "$SOLUTION_ROOT/configs/local/planner-export.yaml"
python openpi-adapter-pretrainer/train_openpi_planner_adapter_autoencoder.py --config "$SOLUTION_ROOT/configs/local/planner-adapter.yaml"
```

**Handoff:** belief, progress/transition, confidence, and history features in rollout NPZ/index/metadata files, plus the planner-adapter parameters consumed by the selected OpenPI recipe. DINO CLS embeddings used for DTW are different from the planner's spatial patch-token caches. Match the label vocabulary and feature dimensions, particularly the early 19-checkpoint versus later 14-checkpoint variants.

## 6. Train the tactile encoder

**Open first:** [Tactile encoder README](https://github.com/Aarvis/RO-FTP-Tactile-Prefix-Encoder).

```bash
cd "$SOLUTION_ROOT/repos/ftp-tactile-prefix-encoder"
cp configs/train_sharpawave_prefix.yaml "$SOLUTION_ROOT/configs/local/tactile-train.yaml"
```

Set dataset/output paths, the pretrained SharpaWave file destination, split/statistics paths, batch/workers, raw-input dropout, training budget, and validation settings. Use that component's PyTorch environment for training and its documented JAX dependencies for conversion.

```bash
python download_sharpawave.py --config "$SOLUTION_ROOT/configs/local/tactile-train.yaml"
python train.py --config "$SOLUTION_ROOT/configs/local/tactile-train.yaml"
python convert_tactile_checkpoint_to_jax.py \
  --checkpoint /absolute/path/to/trained_tactile.pt \
  --output "$SOLUTION_ROOT/artifacts/tactile-jax/params" --prefix-only
python test_tactile_jax_parity.py \
  --checkpoint /absolute/path/to/trained_tactile.pt \
  --jax-params "$SOLUTION_ROOT/artifacts/tactile-jax/params" --prefix-only --random
```

Replace the PyTorch checkpoint placeholder with the selected saved checkpoint. The trainer can auto-spawn across GPUs; follow its config instead of wrapping it in another distributed launcher by default.

**Handoff:** trained PyTorch checkpoint, tactile statistics, and converted JAX parameters. The encoder splits each mosaic into ten fingertips and emits 40 × 2048 tokens per observation. Numeric 60D tactile readings supervise the standalone image encoder. The final policy can run this encoder online; `export_prefix_tokens.py` is optional for workflows consuming saved token arrays. Its export config and native JAX training alternative are documented in the component repo.

## 7. Choose and construct policy targets

**Open first:** [Spline constructor README](https://github.com/Aarvis/RO-spline-constructor), then the chosen [OpenPI recipe](https://github.com/Aarvis/RO-openpi/blob/with_val/src/openpi/training/config.py).

| Target family | Preparation | What the policy predicts |
| --- | --- | --- |
| Direct action chunks | OpenPI selects future commands using horizon and source stride | Future joint targets, converted to deltas relative to the current measured state for training |
| Local cubic B-spline coefficients | Fit a global action spline, then extract local state-relative segments | Packed coefficient vectors plus span information; decode the curve before sending commands |
| B-spline sampled points | Generate point targets from the local fitted curve | Curve points plus width logits, using the corresponding point-target recipe/decoder |

Direct chunks do not require fitting action splines. For horizon `H` and stride `s`, targets use source frames `t, t+s, ..., t+(H-1)s`; all deltas use the same measured state at `t` as anchor. They are not differences recursively accumulated between commands.

For the spline branch, create local copies of the global-action, local-target, and verification configs:

```bash
cd "$SOLUTION_ROOT/repos/spline-constructor"
cp action_episode_spline_constructor/config_global_action_splines.yaml "$SOLUTION_ROOT/configs/local/action-splines.yaml"
cp action_episode_spline_constructor/config_local_delta_action_targets_from_global_cubic_splines.yaml "$SOLUTION_ROOT/configs/local/local-spline-targets.yaml"
cp action_episode_spline_constructor/config_verify_local_delta_action_targets_from_global_cubic_splines.yaml "$SOLUTION_ROOT/configs/local/verify-local-spline-targets.yaml"
```

Edit those copies for your paths and target settings, then run:

```bash
python action_episode_spline_constructor/create_global_action_splines.py --config "$SOLUTION_ROOT/configs/local/action-splines.yaml"
python action_episode_spline_constructor/create_local_delta_action_targets_from_global_cubic_splines.py --config "$SOLUTION_ROOT/configs/local/local-spline-targets.yaml"
python action_episode_spline_constructor/verify_local_delta_action_targets_from_global_cubic_splines.py --config "$SOLUTION_ROOT/configs/local/verify-local-spline-targets.yaml"
```

The source configs are `action_episode_spline_constructor/config_global_action_splines.yaml`, `config_local_delta_action_targets_from_global_cubic_splines.yaml`, and `config_verify_local_delta_action_targets_from_global_cubic_splines.yaml` in the same directory. Set your dataset paths, selection, cubic degree, error threshold, knot spacing/budget, and target-span count.

**Handoff:** `global_action_spline.npz`, local target NPZ files, and their indices under the configured episode arrays/output tree. Ten cubic spans give 13 coefficient vectors; a standard packed coefficient target has 14 rows including widths. These rows are not 14 executable actions. The earlier prototype used a different layout. Keep the recipe, normalization, target files, and decoder paired.

## 8. Train the policy with OpenPI

**Open first:** [RO-openpi, `with_val`](https://github.com/Aarvis/RO-openpi/tree/with_val). For the final training path, also read [the Phase 3 shard contract](https://github.com/Aarvis/RO-openpi/blob/with_val/docs/origami_phase3_mixed_speed_shards.md).

```bash
cd "$SOLUTION_ROOT/repos/openpi"
uv sync
uv run python scripts/train.py --help
```

Follow that fork's environment instructions and lockfile. In particular, preserve its JAX/Flax/Orbax and Transformers compatibility requirements. The supported GPU training workflow is on an appropriately configured Linux/CUDA machine.

Choose a registered recipe in `src/openpi/training/config.py`:

| Recipe | Purpose |
| --- | --- |
| `pi05_origami_comp_action_chunk` | Earlier direct-command experiments with the configured planner/tactile inputs |
| `pi05_origami_comp_action_spline` | Local spline coefficient and width targets |
| `pi05_origami_comp_action_chunk_phase3_build` | Prepare the final mixed-speed source manifests and shards |
| `pi05_origami_comp_action_chunk_phase3` | Train on the completed portable Phase 3 shards |

Before building/training, edit the selected recipe's dataset/manifest/shard/output paths, tactile parameters/statistics, optional planner exports/adapter, normalization assets, initialization checkpoint, and hardware/budget settings. The current Phase 3 parent-checkpoint constant contains a placeholder: replace it with the actual completed Phase 2 `params` path. A fresh π₀.₅ base is not interchangeable with that intended continuation checkpoint.

For a standard direct-chunk experiment:

```bash
uv run python scripts/build_origami_comp_action_chunk_manifest.py --config-name pi05_origami_comp_action_chunk
uv run python scripts/verify_origami_comp_action_chunk_manifest.py --config-name pi05_origami_comp_action_chunk
uv run python scripts/build_origami_comp_action_chunk_shards.py --config-name pi05_origami_comp_action_chunk
uv run python scripts/compute_origami_comp_action_chunk_norm_stats.py --config-name pi05_origami_comp_action_chunk
uv run python scripts/train.py pi05_origami_comp_action_chunk --exp-name origami-chunk-experiment
```

The recipe's backend determines whether training reads videos or completed shards. Building shards alone does not change that selection. Spline recipes have parallel `build_origami_comp_action_spline_*`, normalization, and verification commands in the OpenPI README.

For Phase 3, use the intended build/training machine:

```bash
uv run python scripts/build_origami_comp_action_chunk_manifest.py --config-name pi05_origami_comp_action_chunk_phase3_build
uv run python scripts/verify_origami_comp_action_chunk_phase3_manifest.py --config-name pi05_origami_comp_action_chunk_phase3_build
uv run python scripts/build_origami_comp_action_chunk_phase3_shards.py --config-name pi05_origami_comp_action_chunk_phase3_build --plan-only
uv run python scripts/build_origami_comp_action_chunk_phase3_shards.py --config-name pi05_origami_comp_action_chunk_phase3_build --num-workers 8
uv run python scripts/verify_origami_comp_action_chunk_phase3_shards.py --config-name pi05_origami_comp_action_chunk_phase3 --split all --mode full
uv run python scripts/compute_origami_comp_action_chunk_phase3_norm_stats.py --config-name pi05_origami_comp_action_chunk_phase3
uv run python scripts/verify_origami_comp_action_chunk_phase3_norm_stats.py --config-name pi05_origami_comp_action_chunk_phase3
uv run python scripts/verify_origami_comp_action_chunk_phase3_loader.py --config-name pi05_origami_comp_action_chunk_phase3
uv run python scripts/report_origami_comp_action_chunk_phase3_training_plan.py --config-name pi05_origami_comp_action_chunk_phase3
uv run python scripts/train.py pi05_origami_comp_action_chunk_phase3 --exp-name origami-phase3-experiment
```

Use the realized sample plan to set batch size, completed passes, and train-step/checkpoint settings before the final training command. The checked-in defaults do not establish the historical number of completed epochs. The Phase 3 guide provides source-reconstruction and virtual-plan/replanning checks; run those when building or changing a package.

Phase 3 keeps `H=25`, samples strides 1/2/3, and uses `Fold paper into airplane. Speed: {speed}x.` in the prompt. Configured episode-equivalent coverage is 1.25/0.50/0.25; those values are not exact frame percentages. Every planner input is zero/unavailable. Training reads completed shards and normalization assets, not the original videos or planner rollout NPZ files.

**Handoff:** a selected trained checkpoint with `params/`, its matching assets/normalization, tokenizer, recipe, and model/data revisions. Keep those artifacts together when preparing the inference bundle.

## 9. Package and evaluate the selected policy

Return to the [final-policy quickstart](#final-policy-quickstart). Check the bundle, run a small dataset replay, inspect the output shape and optional-input handling, and then follow the inference repo's protocol/container guide for serving.

The final Phase 3 package is the main inference link for this project. For historical experiment code, the blog can additionally link [coefficient-spline inference](https://github.com/Aarvis/RO-Inference-Comp-Action-Spline) and [early action-chunk inference](https://github.com/Aarvis/RO-Inference-Comp-Action-Chunk). Their different target representations and bundles should remain separate from the final package.

## How the repositories connect

| Producer | Artifact | Consumer | Configuration connection |
| --- | --- | --- | --- |
| This converter | Episode videos, arrays, `meta.json`, metadata index | All processing/training repos | Their dataset-root setting points to the parent of `episodes/` |
| FrameLine | `labels/checkpoints.json` | DTW/planner dataset builder | Manual-label path and vocabulary |
| OOI cropper | `videos/ooi.mp4`, box JSON | DTW and crop-aware planner | Video/label basenames and crop/image-size settings |
| DTW transfer | `labels/transfer_checkpoints.json` | Planner dataset builder | Transferred-label path and label priority |
| Reached-state spline constructor | State spline arrays | Planner history builder | Configured source NPZ basename |
| Planner history/feature builders | Past-frame lookup NPZ and DINO patch caches | Planner dataset/trainer | Lookup basename, embedding subdirectory and filenames |
| Trained planner/exporter | Rollout belief/progress/confidence/history arrays | Planner adapter/OpenPI experiments | Export root, history scheme, dimensions, branch/value variant |
| Tactile training/conversion | JAX prefix-encoder params and tactile statistics | OpenPI initialization | Encoder parameter path and matching statistics |
| Action spline constructor | Local spline target NPZ/index | Spline OpenPI recipe | Target basenames, spans/degree/representation |
| OpenPI builders | Manifests, shards, virtual plan, normalization assets | OpenPI trainer | Matching build/training recipes and backend |
| OpenPI trainer | Selected policy `params/` and assets | Final inference | Bundle checkpoint directory, asset ID, tokenizer, and runtime contract |

For any experiment, record code revisions, resolved configs, dataset/label revision, episode selection, split, normalization, initialization checkpoint, target horizon/stride, and the selected output checkpoint. The module names alone are insufficient to identify a reproducible run.

## Troubleshooting and release scope

| Symptom | Check |
| --- | --- |
| A component clone returns “repository not found” | Confirm its public visibility or obtain access through the contact above. Public access to the OOI, planner, and tactile links still needs verification before the release is considered complete. |
| A model download URL is missing | Origami-trained release URLs are awaiting the author's additions; the upstream artifact table is not a substitute for final policy weights. |
| Converter finds no episodes | Point `--source-root` at the directory containing `season_*` folders and `lerobot3.0` exports. |
| Browser cannot play source videos | Re-export using `--video-codec h264` and inspect FFmpeg/ffprobe availability. |
| Imported DTW file cannot be found | Identify whether you selected the competition, sampled, or standalone route and fix that route's absolute script paths. |
| Planner features have the wrong shape | Match checkpoint vocabulary, patch-token cache, history mode, adapter dimensions, and raw/final selection. |
| Inference cannot restore model weights | Match the selected checkpoint, tokenizer, assets/normalizers, configuration, and vendored source. |
| Phase 3 startup rejects speed/planner flags | Use `ORIGAMI_SPEED=1` or `2`, with the planner disabled. |
| GPU dependencies conflict | Use the component's own environment or supplied container rather than the converter's lightweight environment. |

This guide was assembled from the inspected source and configuration files. Its commands describe the implemented workflows; a full dataset rebuild, GPU training run, or robot evaluation has not been repeated as part of preparing this entry-point repository. Exact release/model revisions, the historical parent checkpoint and scored checkpoint identity must be supplied to reproduce the scored deployment exactly. See the blog for measured results and the distinction between observations and causal conclusions.

## References and contact

- [Technical write-up and videos](https://aarvis.github.io/robotic-origami-iros2026/)
- [Official challenge](https://robotic-origami-challenge.github.io/)
- [Organizer dataset and its CC BY 4.0 attribution requirements](https://huggingface.co/datasets/SharpaIT/Robotic_Origami_Challenge)
- [OpenPI](https://github.com/Physical-Intelligence/openpi)
- [FTP-1](https://ftp1-policy.github.io/) and its [upstream checkpoint](https://huggingface.co/MJJJJ1064/ftp1_v0426_50kstep)
- [DINOv3](https://github.com/facebookresearch/dinov3)

Component repositories, model releases, and datasets retain their own licenses and terms. This entry-point README does not replace those documents or assign a new license to upstream code.

For questions about the implementation, missing release links, repository access, or follow-up experiments, contact **Aakash Arul Mozhi Nambi** at **[aakashjarvis1@gmail.com](mailto:aakashjarvis1@gmail.com)**. Include the component, code revision, selected configuration, and a minimal description of the issue so the relevant stage can be identified.
