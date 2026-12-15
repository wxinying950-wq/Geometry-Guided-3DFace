# FaceStitche C++ reproduction demo

This C++17 demo generates a final colour-corrected 3D mesh from the public physical-mannequin capture described in the Data Availability section of *Geometry-Driven Color Consistency and Texture Blending for High-Fidelity 3D Face Reconstruction* (Computers & Graphics, `CAG-D-26-00309R2`). The output corresponds to the processing stage illustrated in Fig. 18(d–f). Those manuscript panels use a human subject from the restricted Facial3D dataset. The three demo views use the mannequin geometry and colours. The executable entry point is [`Code/cpp/demo.cpp`](Code/cpp/demo.cpp), built as `facestitche_demo`.

The demo verifies cross-view correspondences, applies the recorded 3 × 3 BGR transformation and a sample-based Lab luminance correction, and blends vertex colours. Camera acquisition, point-cloud registration, mesh reconstruction, and estimation of the recorded colour matrix have already been performed. The three rendered views use the same exported mesh and interpolate its vertex colours without additional lighting. Demo measurements describe one mannequin capture. See [submission_info.txt](submission_info.txt) for the submission metadata.

## Requirements

- Windows 11 x64.
- Install [Visual Studio 2022](https://learn.microsoft.com/en-us/visualstudio/releases/2022/release-history) with the **Desktop development with C++** workload, **MSVC v143 x64/x86 build tools**, and a **Windows SDK**. Visual Studio Community 2022 may be used where eligible.
- Install [CMake 3.21 or newer](https://cmake.org/download/) for Windows x64 and select the option to add CMake to `PATH`. Reopen PowerShell, then run `cmake --version`. CMake 3.21 introduced the [Visual Studio 17 2022 generator](https://cmake.org/cmake/help/latest/generator/Visual%20Studio%2017%202022.html).
- The bundled OpenCV 4.5.0 headers, MSVC import library, and compressed runtime are in `Env/opencv/`. The demo runs on the CPU without a camera, a special GPU, Python, Qt, PCL, or an additional OpenCV installation.

The bundled OpenCV files are for Windows x64 and MSVC. Other platforms need a compatible OpenCV installation and their own build configuration.

## Build and run

Extract the repository contents to `C:\FaceStitche-GRSI` (or another writable ASCII-only path such as `C:\Users\Public\Documents\FaceStitche-GRSI`). `C:\FaceStitche-GRSI\reproduce.ps1` and `C:\FaceStitche-GRSI\Input\mesh.ply` should both exist. Open PowerShell and run the script without arguments.

```powershell
Set-Location -LiteralPath C:\FaceStitche-GRSI
.\reproduce.ps1
```

If Windows marks the downloaded script as blocked, review it first and use the equivalent CMake and executable commands below. The commands are shown with complete paths. If you chose a different destination, use its full path throughout.

```powershell
cmake -S C:\FaceStitche-GRSI\Code\cpp -B C:\FaceStitche-GRSI\Code\cpp\build-grsi -G "Visual Studio 17 2022" -A x64
cmake --build C:\FaceStitche-GRSI\Code\cpp\build-grsi --config Release
& C:\FaceStitche-GRSI\Code\cpp\build-grsi\Release\facestitche_demo.exe --root C:\FaceStitche-GRSI
```

CMake selects `Env/opencv` relative to `Code/cpp/CMakeLists.txt`, extracts `opencv_world450.dll.zip` into the build folder, and copies the DLL beside the executable. `--root` names the directory containing `Input/` and `Output/`. The current working directory is used when `--root` is omitted. The supplied data should produce `wrote 121012 vertices and 237779 faces`.

If you use your own compatible OpenCV, configure an empty build directory with `-DOPENCV_INCLUDE_DIR=...`, `-DOPENCV_LIBRARY_DIR=...`, and `-DOPENCV_LIBRARY=...`. Its runtime DLL must then be available to Windows when the executable starts.

## View the final result in MeshLab

1. Install MeshLab if it is not already installed. [Official MeshLab downloads](https://www.meshlab.net/#download)
2. In MeshLab, import `C:\FaceStitche-GRSI\Output\colorfacemesh.obj` after running the demo. Keep `colorfacemesh.mtl` in the same directory. Inspect the vertex-coloured mesh directly at the angles and zoom levels you need.
3. The [representative PNG](figures/representative.png) is the author's 250 × 250 screenshot taken in MeshLab after opening the exported `colorfacemesh.obj`. The program also saves `Output/final_mesh_views.png` as a quick static preview with three fixed views of the same vertex-coloured mesh. MeshLab uses its own camera, lighting, background and on-screen rotation guides, so its screenshots can look different. Use the OBJ in MeshLab to inspect the full result.

Fig. 18(d–f) of the manuscript shows viewer screenshots of the final human-subject mesh. The public mannequin sample illustrates the same viewing-and-capture workflow.

## Repository layout and inputs

```text
Code/cpp/demo.cpp       C++ entry point and fixed capture parameters
Code/cpp/CMakeLists.txt  Build configuration
Code/cpp/mesh_preview.hpp  CPU renderer for the 3D mesh preview
Env/opencv/              Bundled OpenCV 4.5.0 headers, import library, and compressed DLL
Input/                   Five files from one recorded capture
figures/                 Author-supplied 250 × 250 MeshLab screenshot
reproduce.ps1            Parameter-free Windows build and reproduction script
Output/                  Generated on successful execution
```

The five required files in `Input/` are:

| File | Format and role |
| --- | --- |
| `rgb_face_roi_l.png` | Left colour ROI PNG, 839 × 768 pixels; OpenCV reads it as BGR. |
| `rgb_face_roi_r.png` | Right colour ROI PNG, 839 × 768 pixels; OpenCV reads it as BGR. |
| `point_lift.pcd` | Organized left raw XYZ cloud, binary PCD with float32 `x y z`, 1224 × 1024 points. The original project uses the spelling `lift`. |
| `point_right.pcd` | Organized right raw XYZ cloud in the same format and shape. |
| `mesh.ply` | Reconstructed binary little-endian PLY mesh in the right cloud's coordinate system. |

The separate left and right camera `K/Kc/R/T` values, SAC and ICP transforms, colour matrix `M`, RGB width, and padded ROI offsets are embedded in `recordedParameters()` in `demo.cpp`. The right raw depth ROI is fixed at `u=563, v=123, width=348, height=418`. A different capture requires replacing all five inputs and updating these matching fixed parameters together.

## Expected outputs

| File under `Output/` | Contents |
| --- | --- |
| `final_mesh_views.png` | Quick static preview from three fixed angles (1560 × 520), rendered from the same vertex-coloured mannequin mesh that is exported as OBJ. |
| `corrected_left.png` | Corrected left ROI. |
| `stitched_raw.png`, `stitched_matrix.png`, `stitched_reinhard.png` | Raw, matrix-corrected, and Reinhard-corrected montages. |
| `colorfacemesh.obj`, `colorfacemesh.mtl` | Final mesh and its companion material file. The OBJ stores normals and per-vertex sRGB (`v x y z r g b`, each colour channel in [0, 1]). Open the OBJ in MeshLab to inspect the result. |
| `depth_consistency.csv` | One row per checked candidate with keep/reject reason, projected pixels, nearest observed right point, 3D distance, and depth difference. |
| `metrics.json` | Embedded parameters, depth-filter counts, projection counts, and colour-difference summaries. |

The executable overwrites the named outputs on each run. `metrics.json` reports the single-capture statistics, and the `KEEP` rows of `depth_consistency.csv` identify the accepted depth correspondences.

[Bundled OpenCV licence](Env/opencv/LICENSE.txt).
