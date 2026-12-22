# Builds gpu\td27.exe, or gpu\tdn.exe with -Name tdn. Set HS_TOOLS if CUDA and the VS build tools live elsewhere.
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
try { & $nvcc -O3 -std=c++17 -arch=native -o "$Name.exe" "$Name.cu"; if ($LASTEXITCODE) { throw 'build failed' } } finally { Pop-Location }
