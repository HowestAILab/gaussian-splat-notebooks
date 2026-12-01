# Gaussian splatting notebooks

Three Jupyter notebooks that take Gaussian splatting apart, from a single 2D Gaussian to
comparing a reconstructed splat with an AI-generated one. Made for a guest lecture for
AI students at Howest (AI Lab).

| Notebook | What you do | GPU | Colab |
|---|---|---|---|
| [`01_splat_from_scratch_2d`](01_splat_from_scratch_2d.ipynb) | Build a 2D splat renderer in PyTorch, fit an image with Gaussians, densify and prune | optional (faster) | [Open in Colab](https://colab.research.google.com/github/HowestAILab/gaussian-splat-notebooks/blob/main/01_splat_from_scratch_2d.ipynb) |
| [`02_inside_a_reconstruction`](02_inside_a_reconstruction.ipynb) | Open a real 3DGS reconstruction: cameras, point cloud, floaters, a size budget, spherical harmonics | yes (CUDA) | [Open in Colab](https://colab.research.google.com/github/HowestAILab/gaussian-splat-notebooks/blob/main/02_inside_a_reconstruction.ipynb) |
| [`03_reconstruction_vs_generation`](03_reconstruction_vs_generation.ipynb) | Put a reconstruction next to a TripoSplat generation of the same object, then turn both into meshes and colliders | yes (CUDA) | [Open in Colab](https://colab.research.google.com/github/HowestAILab/gaussian-splat-notebooks/blob/main/03_reconstruction_vs_generation.ipynb) |

All the code is already in the notebooks: run the cells one by one and play with the
numbers at **Try it yourself**. Everything they need is in this repository, so they run
without network access.

## The data

The object is a concrete cat statue, a photogrammetry scan by Poly Haven
([Concrete Cat Statue](https://polyhaven.com/a/concrete_cat_statue), CC0).
`tools/render_turntable.py` renders it in Blender, and everything in `data/` comes from
those renders:

| File | What | How it was made |
|---|---|---|
| `data/cat/orbit.mp4` | 10 s video, the camera circles the statue twice, low to high | Blender render |
| `data/cat/colmap.zip` | 150 frames + camera poses + sparse point cloud | COLMAP (GLOMAP global mapper) on the video |
| `data/cat/splat.ply` | the **reconstruction**, 223k Gaussians, SH degree 3 | 3DGS with gsplat 1.5.3, 7,000 steps, MCMC densification |
| `data/cat/triposplat.ply` | the **generation**, 262k Gaussians | TripoSplat (via ComfyUI) from `cat_front.png` alone |
| `data/photos/cat_*.png` | front, back, left, right, transparent background | Blender render |

Because the input is rendered, you know what the statue really looks like. The pipeline
does not: it only gets the frames, just as it would from a phone video.

To render the data again (Blender 4.2 or later):

```bash
blender -b --factory-startup -P tools/render_turntable.py -- concrete_cat_statue_2k.gltf out/ all
ffmpeg -framerate 30 -i out/frames/f_%04d.png -c:v libx264 -pix_fmt yuv420p -crf 18 orbit.mp4
```

## Running the notebooks

### Google Colab

Click **Open in Colab** next to a notebook in the table above (or *File → Open notebook →
GitHub* in Colab and paste this repository's URL), choose a GPU runtime (*Runtime → Change runtime type → T4 GPU*) and run
the cells in order. To keep your changes, use *File → Save a copy in Drive*. The first
code cell notices it runs in Colab: it clones this
repository (for `data/` and `gastles_utils.py`) and installs gsplat. The first render in
notebooks 2 and 3 compiles gsplat's CUDA code, which takes a few minutes once per session.

### On your own machine

You need an NVIDIA GPU with CUDA for notebooks 2 and 3; notebook 1 also runs on a CPU.

```bash
git clone https://github.com/HowestAILab/gaussian-splat-notebooks
cd gaussian-splat-notebooks
python -m venv .venv && source .venv/bin/activate
pip install torch --index-url https://download.pytorch.org/whl/cu128   # pick the build for your CUDA
pip install -r requirements.txt
jupyter lab
```

gsplat compiles its CUDA code on first use; that needs the CUDA toolkit (`nvcc`) matching
your PyTorch build.

### With Docker

The lecture image has everything in it, including these notebooks and the data:

```bash
docker run --rm --gpus all -p 127.0.0.1:8888:8888 ghcr.io/howestailab/gs-notebook:latest
```

Then open http://localhost:8888. The notebooks are copied to `~/gaussian-splatting` on
first start.

## Licence

- Code (notebooks, `gastles_utils.py`, `tools/`): MIT, see [LICENSE](LICENSE).
- Data in `data/`: derived from a CC0 asset by Poly Haven and released under
  [CC0 1.0](https://creativecommons.org/publicdomain/zero/1.0/) as well.
