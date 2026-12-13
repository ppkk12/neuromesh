# NeuroMesh launcher - one-line installer for Windows (served by the pool Worker, which fills in its origin).
#   irm __NEUROMESH_ORIGIN__/install.ps1 | iex
# Installs into %LOCALAPPDATA%\NeuroMesh: a portable Node.js (only if Node 22+ is missing; SHA-256 checked against
# nodejs.org) and the launcher bundle, adds a "NeuroMesh" Start menu / desktop shortcut, then starts the launcher.
# Nothing is installed system-wide and no administrator rights are needed.
$ErrorActionPreference = 'Stop'
$ProgressPreference = 'SilentlyContinue'
$Origin = '__NEUROMESH_ORIGIN__'
$Dir = Join-Path $env:LOCALAPPDATA 'NeuroMesh'
New-Item -ItemType Directory -Force -Path $Dir | Out-Null

function Test-Node22([string]$exe) {
  try {
    $v = & $exe -v 2>$null
    return ($v -match '^v(\d+)\.') -and ([int]$Matches[1] -ge 22)
  } catch { return $false }
}

$Node = $null
$onPath = Get-Command node -ErrorAction SilentlyContinue
if ($onPath -and (Test-Node22 $onPath.Source)) { $Node = $onPath.Source }
if (-not $Node) {
  $NodeDir = Join-Path $Dir 'node'
  $found = Get-ChildItem -Path $NodeDir -Filter node.exe -Recurse -ErrorAction SilentlyContinue | Select-Object -First 1
  if (-not $found) {
    $arch = if ($env:PROCESSOR_ARCHITECTURE -eq 'ARM64') { 'arm64' } else { 'x64' }
    Write-Host 'Node.js (portable) をダウンロードしています...'
    $base = 'https://nodejs.org/dist/latest-v24.x/'
    $sums = (Invoke-WebRequest -UseBasicParsing ($base + 'SHASUMS256.txt')).Content
    $line = ($sums -split "`n") | Where-Object { $_ -match ('node-v[\d.]+-win-' + $arch + '\.zip\s*$') } | Select-Object -First 1
    if (-not $line) { throw 'Node.js の配布ファイルが見つかりません' }
    $parts = $line.Trim() -split '\s+'
    $zip = Join-Path $Dir $parts[1]
    Invoke-WebRequest -UseBasicParsing ($base + $parts[1]) -OutFile $zip
    if ((Get-FileHash $zip -Algorithm SHA256).Hash -ne $parts[0].ToUpperInvariant()) { Remove-Item $zip; throw 'Node.js のチェックサムが一致しません' }
    Expand-Archive -Path $zip -DestinationPath $NodeDir -Force
    Remove-Item $zip
    $found = Get-ChildItem -Path $NodeDir -Filter node.exe -Recurse | Select-Object -First 1
  }
  $Node = $found.FullName
}

Write-Host 'NeuroMesh ランチャーをダウンロードしています...'
$App = Join-Path $Dir 'neuromesh-worker.mjs'
Invoke-WebRequest -UseBasicParsing ($Origin + '/neuromesh-worker.mjs') -OutFile $App

# shortcuts for next time (Start menu + desktop); NEUROMESH_NO_SHORTCUT=1 skips them
if ($env:NEUROMESH_NO_SHORTCUT -ne '1') { try {
  $shell = New-Object -ComObject WScript.Shell
  $targets = @((Join-Path ([Environment]::GetFolderPath('Programs')) 'NeuroMesh.lnk'), (Join-Path ([Environment]::GetFolderPath('Desktop')) 'NeuroMesh.lnk'))
  foreach ($t in $targets) {
    $s = $shell.CreateShortcut($t)
    $s.TargetPath = $Node
    $s.Arguments = '"' + $App + '" --server ' + $Origin
    $s.WorkingDirectory = $Dir
    $s.Description = 'NeuroMesh launcher'
    $s.Save()
  }
  Write-Host '次回からはスタートメニューかデスクトップの「NeuroMesh」で起動できます。'
} catch { } }

Write-Host 'ランチャーを起動します（このウィンドウを閉じると停止します）...'
& $Node $App --server $Origin
