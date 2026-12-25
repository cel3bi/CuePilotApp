# Builds legacy-detect.exe from the ORIGINAL repo-root Sources/ modules.
#
# SwiftPM rejects target paths outside the package root, so this copies
# Sources/{CueGeometry,CueDiagnostics,CueVision} into ./_src (gitignored)
# fresh on every build and records which commit they came from. The files
# under Sources/ are only read, never changed.
#
# Usage: powershell -ExecutionPolicy Bypass -File build.ps1 [-Configuration release|debug]
param(
    [ValidateSet('release', 'debug')]
    [string]$Configuration = 'release'
)
$ErrorActionPreference = 'Stop'
$here = $PSScriptRoot
$repo = (Resolve-Path (Join-Path $here '..\..\..\..')).Path
$modules = 'CueGeometry', 'CueDiagnostics', 'CueVision'

# Fresh copy of the original sources. Refuse to delete through any link.
$src = Join-Path $here '_src'
if (Test-Path $src) {
    $links = Get-ChildItem $src -Recurse -Force | Where-Object { $_.Attributes -band [IO.FileAttributes]::ReparsePoint }
    if ($links) { throw "_src contains links ($($links[0].FullName)); remove them with 'cmd /c rmdir' first" }
    Remove-Item $src -Recurse -Force
}
New-Item -ItemType Directory -Force $src | Out-Null
foreach ($m in $modules) {
    Copy-Item (Join-Path $repo "Sources\$m") (Join-Path $src $m) -Recurse
}
$rev = git -C $repo rev-parse HEAD
$dirty = git -C $repo status --porcelain -- ($modules | ForEach-Object { "Sources/$_" })
@("commit $rev", "uncommitted changes in copied modules: $(if ($dirty) { "YES`n$($dirty -join "`n")" } else { 'none' })") |
    Set-Content (Join-Path $src 'SOURCE_REV.txt') -Encoding utf8
Write-Host "copied $($modules -join ', ') from $repo\Sources @ $rev"

# A shell opened before the Swift install won't have it on PATH yet.
if (-not (Get-Command swift -ErrorAction SilentlyContinue)) {
    $env:Path = [Environment]::GetEnvironmentVariable('Path', 'Machine') + ';' +
        [Environment]::GetEnvironmentVariable('Path', 'User')
}
if (-not $env:SDKROOT) { $env:SDKROOT = [Environment]::GetEnvironmentVariable('SDKROOT', 'User') }
if (-not (Get-Command swift -ErrorAction SilentlyContinue)) { throw 'swift not found on PATH' }

swift build -c $Configuration --package-path $here
if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }
# SwiftPM's output dir differs by build system/version (6.4 uses
# .build\out\Products\Release-windows-x86_64), so copy to one stable path.
$bin = (swift build -c $Configuration --package-path $here --show-bin-path | Select-Object -Last 1).Trim()
Copy-Item (Join-Path $bin 'legacy-detect.exe') (Join-Path $here '.build\legacy-detect.exe') -Force
Write-Host "built $here\.build\legacy-detect.exe ($Configuration, from $bin)"
