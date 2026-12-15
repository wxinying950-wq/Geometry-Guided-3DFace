$ErrorActionPreference = 'Stop'

$repo = $PSScriptRoot
$source = Join-Path $repo 'Code\cpp'
$build = Join-Path $source 'build-grsi'

cmake -S $source -B $build -G 'Visual Studio 17 2022' -A x64
if ($LASTEXITCODE -ne 0) { throw 'CMake configuration failed. See README.md for the Windows prerequisites.' }

cmake --build $build --config Release
if ($LASTEXITCODE -ne 0) { throw 'The Release build failed.' }

$exe = Join-Path $build 'Release\facestitche_demo.exe'
& $exe --root $repo
if ($LASTEXITCODE -ne 0) { throw 'FaceStitche did not complete successfully.' }

$output = Join-Path $repo 'Output'
$viewer = Join-Path $output 'view-model.html'
& (Join-Path $repo 'Code\viewer\export-viewer.ps1') `
    -Mesh (Join-Path $output 'colorfacemesh.obj') -Destination $viewer

Write-Output $viewer
Write-Output (Join-Path $output 'final_mesh_views.png')
