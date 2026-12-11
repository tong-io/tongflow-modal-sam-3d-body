"""Modal deploy entry for SAM 3D Body (Meta, single-image human mesh recovery).

Implements two slots:
- ``image-gen-model``: one input image -> one GLB containing the recovered 3D
  mesh of every detected person (MHR parametric body, vertex colors, people
  placed by their predicted camera translation).
- ``video-gen-model``: monocular video motion capture -> animated MHR
  character GLB (body + hands; face/jaw branches unlocked experimentally).

Pipeline per call: SAM 3 detects people (text prompt "person"), SAM 3D Body
regresses the full-body MHR mesh per person with default camera intrinsics;
the meshes are merged and exported as one GLB.

Licensing (checked 2026-12-11): every component is commercially usable —
SAM 3D Body / DINOv3 / SAM 3 weights (SAM License family), MHR (Apache-2.0).
Upstream's default ViTDet-H detector was dropped (its COCO weights carry no
licence and are fine-tuned from CC BY-NC MAE weights), and so was the MoGe-2
FOV estimator (weights relicensed CC BY-NC-SA 4.0 on 2026-12-11).

The ``facebook/sam-3d-body-*`` and ``facebook/sam3`` checkpoints are gated on
Hugging Face: accept the terms on both repo pages, then put that account's
``HF_TOKEN`` in TongFlow Settings before first use.

Deploy:           modal deploy deploy.py
Download weights: modal run download.py::download
"""

from __future__ import annotations

import os
from pathlib import Path

import modal
from tongflow import deploy
from tongflow.models.image_gen_model import ImageGenModelInput, ImageGenModelOutput
from tongflow.models.video_gen_model import VideoGenModelInput, VideoGenModelOutput
from tongflow.node_slots import NodeSlots
from tongflow.protocol import asset, prompt_media_to_bytes
from tongflow.slots import current_params, node_slot


def _adv(name: str, default):
    """Advanced-section override (``TONGFLOW_SLOT_PARAMS``) or the plugin default."""
    v = current_params().get(name)
    if v is None:
        return default
    if isinstance(default, bool):
        return bool(v)
    if isinstance(default, int):
        return int(v)
    if isinstance(default, float):
        return float(v)
    return v

# Per-run knobs offered under the node's collapsed "Advanced" section.
# Pure literal (the platform scanner reads it by AST, never imports this
# module). Values reach the handlers via current_params(); an untouched
# control is absent there and falls back to the plugin default.
TONGFLOW_SLOT_PARAMS = {
    "image-gen-model": {
        "bbox_threshold": {"type": "number", "default": 0.5, "min": 0.1, "max": 0.9, "step": 0.05, "label": "Person detection threshold"},
    },
    "video-gen-model": {
        "bbox_threshold": {"type": "number", "default": 0.5, "min": 0.1, "max": 0.9, "step": 0.05, "label": "Person detection threshold"},
    },
}

# Slots this plugin is the default implementation of: the node picker lists
# it first and a newly added node preselects it. Read statically by the
# scanner (never executed), so any SDK version imports this file fine.
TONGFLOW_DEFAULT_SLOTS = ["video-gen-model"]

REPO_URL = "https://github.com/facebookresearch/sam-3d-body.git"
# Pin the upstream revision so redeploys are reproducible (main moves).
REPO_REV = "b5c765a0d89d789985e186d396315e7590887b94"
REPO_DIR = "/app/sam-3d-body"
# SAM 3 (detector) — pinned for reproducible builds.
SAM3_URL = "https://github.com/facebookresearch/sam3.git"
SAM3_REV = "e5c4f025d249bee7882e25251e6c331f3830d101"

# Plugin-internal knobs — NOT ABI fields.
MODEL_ID = os.environ.get("SAM_3D_BODY_MODEL", "facebook/sam-3d-body-dinov3")
BBOX_THRESHOLD = float(os.environ.get("SAM_3D_BODY_BBOX_THRESHOLD", 0.5))
MESH_RGBA = (166, 189, 219, 255)

volume = modal.Volume.from_name("models", create_if_missing=True)
# The checkpoint repo is gated: forward the local HF_TOKEN (TongFlow Settings)
# into the container so snapshot downloads authenticate.
secrets = modal.Secret.from_dict({"HF_TOKEN": os.environ.get("HF_TOKEN", "")})

app = modal.App(Path(__file__).resolve().parent.name)

image = (
    # devel base + clang were needed when detectron2 (ViTDet) compiled its CUDA
    # ops here; kept so the image stays close to the verified build.
    modal.Image.from_registry(
        "nvidia/cuda:12.8.1-devel-ubuntu22.04", add_python="3.11"
    )
    .apt_install("git", "clang", "libgl1", "libglib2.0-0")
    .env({"TORCH_CUDA_ARCH_LIST": "8.6;8.9;9.0"})
    .pip_install(
        "torch==2.7.1",
        "torchvision==0.22.1",
        extra_index_url="https://download.pytorch.org/whl/cu128",
    )
    # INSTALL.md's dependency line, minus train/dev-only extras
    # (wandb, black, pytest, tensorboard, submitit, ...).
    .pip_install(
        "pytorch-lightning",
        "pyrender",
        "opencv-python-headless",
        "yacs",
        "scikit-image",
        "einops",
        "timm",
        "dill",
        "pandas",
        "rich",
        "hydra-core",
        "hydra-colorlog",
        "pyrootutils",
        "webdataset",
        "networkx==3.2.1",
        "roma",
        "joblib",
        "xtcocotools",
        "loguru",
        "optree",
        "fvcore",
        "pycocotools",
        "huggingface_hub",
        "trimesh",
        "omegaconf",
        # SAM 3 runtime deps (sam3 itself is installed with --no-deps below:
        # its numpy<2 pin would fight opencv's numpy>=2).
        "ftfy==6.1.1",
        "regex",
        "iopath>=0.1.10",
        "tqdm",
        "psutil",  # imported at module level by sam3_video_predictor, undeclared
        # sam3 locates its BPE vocab via pkg_resources (gone in setuptools 81).
        "setuptools<81",
    )
    .pip_install(f"git+{SAM3_URL}@{SAM3_REV}", extra_options="--no-deps")
    .pip_install("tongflow==1.0.0", "fastapi[standard]")
    .run_commands(
        f"git clone {REPO_URL} {REPO_DIR}",
        f"git -C {REPO_DIR} checkout {REPO_REV}",
        # Unlock the regression head's face-expression and jaw outputs — the
        # released code zeroes both (mhr_head.py) although the network
        # predicts them. Whether the released weights actually trained these
        # branches shows in the "mocap: expr stats" task log; MOCAP_EXPR=0
        # turns the morph output off if they turn out to be noise.
        "sed -i 's/pred_face = pred\\[:, count : count + self.num_face_comps\\] \\* 0/pred_face = pred[:, count : count + self.num_face_comps]/' "
        f"{REPO_DIR}/sam_3d_body/models/heads/mhr_head.py",
        "sed -i 's/pred_pose_euler\\[:, -3:\\] = 0/pass  # jaw unlocked/' "
        f"{REPO_DIR}/sam_3d_body/models/heads/mhr_head.py",
        # SAM 3 detector runs under bf16 autocast (see _boot); its boxes come
        # back as bfloat16, which numpy cannot take.
        "sed -i 's/boxes = boxes\\[confident_idx\\].cpu().numpy()/boxes = boxes[confident_idx].float().cpu().numpy()/' "
        f"{REPO_DIR}/tools/build_detector.py",
    )
    # The repo is not a package: import sam_3d_body/tools straight from the
    # clone. Caches (HF snapshots of SAM 3D Body and SAM 3) live on the volume.
    .env(
        {
            "PYTHONPATH": f"{REPO_DIR}:/opt/sam3d_plugin",
            "HF_HOME": "/models/hf",
            "FVCORE_CACHE": "/models/fvcore",
        }
    )
    # Mounted at runtime (copy defaults to False) so every deploy ships the
    # latest mocap pipeline without baking a cacheable image layer.
    .add_local_file(str(Path(__file__).resolve().parent / "mocap.py"), "/opt/sam3d_plugin/mocap.py")
    .add_local_file(str(Path(__file__).resolve().parent / "gltf_writer.py"), "/opt/sam3d_plugin/gltf_writer.py")
)

with image.imports():
    import io

    import cv2
    import numpy as np
    import trimesh

    import mocap as mocap_pipeline


@deploy
@app.cls(
    image=image,
    gpu="L40S",
    volumes={"/models": volume},
    secrets=[secrets],
    timeout=3600,
    scaledown_window=2,
)
class Inference:
    @modal.enter()
    def _boot(self) -> None:
        """Load the estimator stack once; reused across calls (warm)."""
        from sam_3d_body import SAM3DBodyEstimator, load_sam_3d_body_hf
        from tools.build_detector import HumanDetector

        model, model_cfg = load_sam_3d_body_hf(MODEL_ID, device="cuda")
        self.estimator = SAM3DBodyEstimator(
            sam_3d_body_model=model,
            model_cfg=model_cfg,
            # SAM 3 instead of upstream's default ViTDet (licence, see top).
            human_detector=HumanDetector(name="sam3", device="cuda"),
            human_segmentor=None,
            # No FOV estimator: MoGe-2 is non-commercial; default intrinsics.
            fov_estimator=None,
        )
        # SAM 3 is meant to run under bf16 autocast (its own examples enter it
        # globally); without it the detector fails with a BFloat16/Float
        # matmul mismatch. Scope it to detection only.
        import torch

        det = self.estimator.detector
        _detect = det.detector_func

        def _detect_bf16(detector, img, **kwargs):
            with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
                return _detect(detector, img, **kwargs)

        det.detector_func = _detect_bf16
        # Persist whatever the first boot downloaded (HF snapshots) so later
        # cold starts are download-free.
        volume.commit()

    @modal.method()
    @node_slot(NodeSlots.IMAGE_GEN_MODEL)
    def image_gen_model(self, input: ImageGenModelInput) -> ImageGenModelOutput:
        """One image -> one GLB with every detected person's 3D body mesh.

        text/width/height/seed are part of the image-gen-model contract but
        mesh recovery is deterministic and image-only, so they are ignored.
        """
        try:
            raw = prompt_media_to_bytes(input.image)
            bgr = cv2.imdecode(np.frombuffer(raw, np.uint8), cv2.IMREAD_COLOR)
            if bgr is None:
                raise RuntimeError("could not decode input image")
            rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)

            outputs = self.estimator.process_one_image(
                rgb, bbox_thr=_adv("bbox_threshold", BBOX_THRESHOLD)
            )
            if not outputs:
                raise RuntimeError("no person detected in the image")

            faces = self.estimator.faces
            meshes = []
            for person in outputs:
                verts = np.asarray(person["pred_vertices"], dtype=np.float64)
                cam_t = np.asarray(person["pred_cam_t"], dtype=np.float64)
                mesh = trimesh.Trimesh(
                    vertices=verts + cam_t,
                    faces=faces.copy(),
                    vertex_colors=np.tile(MESH_RGBA, (verts.shape[0], 1)),
                    process=False,
                )
                meshes.append(mesh)
            merged = trimesh.util.concatenate(meshes)
            # Camera coords are y-down/z-forward; glTF viewers expect y-up.
            merged.apply_transform(np.diag([1.0, -1.0, -1.0, 1.0]))

            buf = io.BytesIO()
            merged.export(buf, file_type="glb")
            data = buf.getvalue()
        except Exception as e:
            return ImageGenModelOutput(success=False, error=str(e))
        return ImageGenModelOutput(
            success=True,
            model=asset(data, mime="model/gltf-binary", filename="bodies.glb"),
        )

    @modal.method()
    @node_slot(NodeSlots.VIDEO_GEN_MODEL)
    def video_gen_model(self, input: VideoGenModelInput) -> VideoGenModelOutput:
        """Monocular video motion capture -> animated MHR character GLB.

        Per-frame full inference (body + hand decoders; face/jaw branches
        unlocked at image build), One-Euro temporal smoothing, single subject
        (largest person, IoU-tracked across frames).
        """
        try:
            video = prompt_media_to_bytes(input.video)
            data = mocap_pipeline.capture(
                self.estimator, video, bbox_thr=_adv("bbox_threshold", BBOX_THRESHOLD), progress=print
            )
        except Exception as e:
            return VideoGenModelOutput(
                success=False, error=f"{type(e).__name__}: {e}"
            )
        return VideoGenModelOutput(
            success=True,
            model=asset(data, mime="model/gltf-binary", filename="mocap.glb"),
        )

    @modal.fastapi_endpoint(method="GET", label=f"{Path(__file__).resolve().parent.name}-serve")
    def serve(self, taskId: str = "", token: str = "", origin: str = ""):
        from fastapi.responses import StreamingResponse
        from tongflow import serve_stream_from_spec

        return StreamingResponse(
            serve_stream_from_spec(
                origin, taskId, token, __file__,
                invoke=lambda m, inp: getattr(self, m).local(inp),
            ),
            media_type="text/event-stream",
            headers={"Cache-Control": "no-cache", "Access-Control-Allow-Origin": "*"},
        )

