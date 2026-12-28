# Builds gpu\td27.exe, or another with -Name: limit, tdn, card for scoring late rounds (gpu/late.mjs), or one of the .cpp files. Set HS_TOOLS if CUDA and the VS build tools live elsewhere.
param([string]$Name = 'td27')
$ErrorActionPreference = 'Stop'
$tools = if ($env:HS_TOOLS) { $env:HS_TOOLS } else { 'D:\Tools' }
$vcvars = Join-Path $tools 'VS2022BT\VC\Auxiliary\Build\vcvars64.bat'
$nvcc = Join-Path $tools 'CUDA\13.3\bin\nvcc.exe'
foreach ($p in $vcvars, $nvcc) { if (-not (Test-Path $p)) { throw "Missing tool: $p" } }
foreach ($line in (& cmd.exe /c "`"$vcvars`" >nul 2>&1 && set")) {
  $i = $line.IndexOf('='); if ($i -gt 0) { Set-Item -Path "Env:$($line.Substring(0,$i))" -Value $line.Substring($i+1) }
}
Push-Location $PSScriptRoot
try {
  if (Test-Path "$Name.cu") { & $nvcc -O3 -std=c++17 -arch=native -o "$Name.exe" "$Name.cu" } else { & cl.exe /nologo /O2 /std:c++17 /arch:AVX2 /EHsc /Fo"$env:TEMP\$Name.obj" /Fe"$Name.exe" "$Name.cpp" }
  if ($LASTEXITCODE) { throw 'build failed' }
} finally { Pop-Location }
