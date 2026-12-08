# ALM Studio installer for Windows (x86_64).
#
# Usage:
#   irm https://alm.realm.ws/install.ps1 | iex
#
# Optional environment variables:
#   ALM_HOME       Override install root (default: %LOCALAPPDATA%\Realm\ALM)
#   ALM_VERSION    Explicit version to install (default: latest GitHub release)
#   ALM_PORT       Loopback port for `alm serve` (default: 4821)
#   ALM_NO_LAUNCH  Set to 1 to install without starting `alm serve --open`

$ErrorActionPreference = "Stop"
$ProgressPreference = "SilentlyContinue"

$Repo = "realminc/alm"
$Port = if ($env:ALM_PORT) { $env:ALM_PORT } else { "4821" }
$NoLaunch = ($env:ALM_NO_LAUNCH -eq "1")

function Say([string]$Message) {
    Write-Host "[alm] $Message"
}

if (-not [Environment]::Is64BitOperatingSystem) {
    throw "[alm] Prebuilt Windows bundles require 64-bit x86_64 Windows."
}

$Arch = $env:PROCESSOR_ARCHITECTURE
if ($Arch -and $Arch -ne "AMD64") {
    throw "[alm] Prebuilt Windows bundles currently target x86_64/AMD64 (found $Arch)."
}

if ($env:ALM_VERSION) {
    $Version = $env:ALM_VERSION.TrimStart("v")
} else {
    Say "Checking latest release from github.com/$Repo..."
    $Release = Invoke-RestMethod -Uri "https://api.github.com/repos/$Repo/releases/latest" -Headers @{
        "Accept"     = "application/vnd.github+json"
        "User-Agent" = "alm-installer"
    }
    if (-not $Release.tag_name) {
        throw "[alm] Could not determine latest release tag from GitHub."
    }
    $Version = $Release.tag_name.TrimStart("v")
}

$Asset = "alm-$Version-windows-x86_64.zip"
$BaseUrl = "https://github.com/$Repo/releases/download/v$Version"
$TempDir = Join-Path ([IO.Path]::GetTempPath()) ("alm-install-" + [Guid]::NewGuid().ToString("N"))
New-Item -ItemType Directory -Path $TempDir -Force | Out-Null

try {
    Say "Downloading ALM v$Version (windows-x86_64)..."
    $SumsPath = Join-Path $TempDir "SHA256SUMS.txt"
    $ArchivePath = Join-Path $TempDir $Asset
    Invoke-WebRequest -Uri "$BaseUrl/SHA256SUMS.txt" -OutFile $SumsPath -UseBasicParsing
    Invoke-WebRequest -Uri "$BaseUrl/$Asset" -OutFile $ArchivePath -UseBasicParsing

    $ExpectedSha = $null
    foreach ($Line in Get-Content -Path $SumsPath) {
        if ($Line -match '^\s*([0-9a-fA-F]{64})\s+\*?(.+?)\s*$') {
            if ($Matches[2] -eq $Asset) {
                $ExpectedSha = $Matches[1].ToLowerInvariant()
                break
            }
        }
    }
    if (-not $ExpectedSha) {
        throw "[alm] SHA256SUMS.txt does not list $Asset."
    }

    $ActualSha = (Get-FileHash -Path $ArchivePath -Algorithm SHA256).Hash.ToLowerInvariant()
    if ($ActualSha -ne $ExpectedSha) {
        throw "[alm] SHA-256 verification failed for $Asset (expected $ExpectedSha, got $ActualSha)."
    }
    Say "Verified SHA-256: $ActualSha"

    $ExtractDir = Join-Path $TempDir "extract"
    Expand-Archive -LiteralPath $ArchivePath -DestinationPath $ExtractDir -Force
    $BundleDir = Join-Path $ExtractDir "alm-$Version-windows-x86_64"
    $BundleBin = Join-Path $BundleDir "bin\alm.exe"
    if (-not (Test-Path -LiteralPath $BundleBin)) {
        throw "[alm] Archive is missing bin\alm.exe."
    }

    Say "Installing ALM v$Version..."
    & $BundleBin install --from $BundleDir
    if ($LASTEXITCODE -ne 0) {
        throw "[alm] alm install exited with code $LASTEXITCODE."
    }

    $InfoJson = (& $BundleBin models info --json) | ConvertFrom-Json
    $RuntimeRoot = if ($InfoJson.runtimeRoot) {
        $InfoJson.runtimeRoot
    } elseif ($env:ALM_HOME) {
        $env:ALM_HOME
    } else {
        Join-Path $env:LOCALAPPDATA "Realm\ALM"
    }

    $BinDir = Join-Path $RuntimeRoot "bin"
    New-Item -ItemType Directory -Path $BinDir -Force | Out-Null
    $LauncherPath = Join-Path $BinDir "alm.cmd"
    $LauncherBody = @'
@echo off
setlocal
set "ALM_ROOT=%ALM_HOME%"
if "%ALM_ROOT%"=="" set "ALM_ROOT=__ALM_RUNTIME_ROOT__"
for /f "usebackq delims=" %%V in (`powershell -NoProfile -Command "$a = Get-Content -Raw -LiteralPath (Join-Path $env:ALM_ROOT 'active.json') -ErrorAction SilentlyContinue | ConvertFrom-Json; if ($a -and $a.runtime -and $a.runtime.version) { $a.runtime.version }"`) do set "ALM_VER=%%V"
if "%ALM_VER%"=="" (
    echo [alm] error: no installed ALM runtime found under %ALM_ROOT% 1>&2
    exit /b 1
)
"%ALM_ROOT%\runtime\%ALM_VER%\alm.exe" %*
'@
    $LauncherBody = $LauncherBody.Replace("__ALM_RUNTIME_ROOT__", $RuntimeRoot)
    Set-Content -LiteralPath $LauncherPath -Value $LauncherBody -Encoding ASCII

    if (-not $env:ALM_HOME) {
        $UserPath = [Environment]::GetEnvironmentVariable("Path", "User")
        $Entries = if ($UserPath) { $UserPath -split ";" } else { @() }
        if ($Entries -notcontains $BinDir) {
            $NewPath = if ($UserPath) { "$UserPath;$BinDir" } else { $BinDir }
            [Environment]::SetEnvironmentVariable("Path", $NewPath, "User")
            $env:Path = "$env:Path;$BinDir"
            Say "Added $BinDir to your user PATH."
        }
    }

    Say "Installed ALM v$Version into $RuntimeRoot"
    Say "Launcher: $LauncherPath"

    if ($NoLaunch) {
        Say "Run 'alm serve --open' whenever you are ready."
        return
    }

    $Url = "http://127.0.0.1:$Port"
    $Running = $false
    try {
        $null = Invoke-WebRequest -Uri "$Url/healthz" -TimeoutSec 2 -UseBasicParsing
        $Running = $true
    } catch {
        $Running = $false
    }

    if ($Running) {
        Say "ALM Studio is already running at $Url (stop it from About to restart on v$Version)."
        Start-Process $Url
        return
    }

    Say "Starting ALM Studio at $Url (stop anytime from the About modal or Ctrl+C)..."
    & $LauncherPath serve --port $Port --open
} finally {
    if (Test-Path -LiteralPath $TempDir) {
        Remove-Item -LiteralPath $TempDir -Recurse -Force -ErrorAction SilentlyContinue
    }
}
