#requires -Version 5.1
<#
.SYNOPSIS
Installs the official Ferrum Windows x64 release for the current user.
.PARAMETER Version
Optional formal version, for example 0.8.9. The default is the latest formal release.
#>
[CmdletBinding()]
param([string]$Version = '', [ValidateSet('auto','cpu','cuda')][string]$Backend = 'auto')

Set-StrictMode -Version Latest
$ErrorActionPreference = 'Stop'

function ConvertTo-FerrumVersion {
    param([Parameter(Mandatory=$true)][string]$Value)
    if ($Value -notmatch '^v?((0|[1-9][0-9]*)\.(0|[1-9][0-9]*)\.(0|[1-9][0-9]*))$') {
        throw 'Version must be a formal version such as 0.8.9.'
    }
    return $Matches[1]
}

function Select-FerrumRelease {
    param([Parameter(Mandatory=$true)][object]$Release, [string]$RequestedVersion = '', [ValidateSet('cpu','cuda')][string]$SelectedBackend = 'cuda')
    if ($Release.draft -isnot [bool] -or $Release.prerelease -isnot [bool] -or $Release.draft -or $Release.prerelease) {
        throw 'Ferrum installation requires a published formal release.'
    }
    $resolved = ConvertTo-FerrumVersion -Value ([string]$Release.tag_name)
    if ([string]$Release.tag_name -cne ('v'+$resolved)) { throw 'Release tag is not canonical.' }
    if ($RequestedVersion -and $resolved -cne (ConvertTo-FerrumVersion -Value $RequestedVersion)) { throw 'Release version does not match the request.' }
    $suffix = if ($SelectedBackend -eq 'cpu') { 'cpu' } else { 'cuda-sm89' }
    $name = 'ferrum-'+$resolved+'-windows-x86_64-'+$suffix+'-setup.exe'
    $selected = @()
    foreach ($assetName in @($name, ($name+'.sha256'))) {
        $matchingAssets = @($Release.assets | Where-Object { [string]$_.name -ceq $assetName })
        if ($matchingAssets.Count -ne 1) { throw ('Release v'+$resolved+' does not provide exactly one '+$assetName+'. No Windows installer was selected.') }
        $asset = $matchingAssets[0]
        $expected = 'https://github.com/sizzlecar/ferrum-infer-rs/releases/download/v'+$resolved+'/'+$assetName
        if ([string]$asset.browser_download_url -cne $expected -or [long]$asset.size -le 0) { throw 'Release asset URL or byte size is invalid.' }
        $cdn = 'https://ferrum.pandaailabs.com/downloads/v'+$resolved+'/'+$assetName
        $selected += [pscustomobject]@{name=$assetName;url=$expected;cdn_url=$cdn;size=[long]$asset.size}
    }
    return [pscustomobject]@{version=$resolved;setup=$selected[0];checksum=$selected[1]}
}

function ConvertFrom-FerrumChecksum {
    param([Parameter(Mandatory=$true)][string]$Text, [Parameter(Mandatory=$true)][string]$AssetName)
    $line = $Text.Trim()
    $match = [regex]::Match($line, '^([0-9a-fA-F]{64})(?:[ \t]+\*?([a-zA-Z0-9._-]+))?$')
    if (-not $match.Success -or ($match.Groups[2].Success -and $match.Groups[2].Value -cne $AssetName)) {
        throw 'Installer checksum is malformed or names a different asset.'
    }
    return $match.Groups[1].Value.ToLowerInvariant()
}

function Confirm-FerrumFile {
    param([Parameter(Mandatory=$true)][string]$Path, [Parameter(Mandatory=$true)][string]$Sha256)
    if ($Sha256 -cnotmatch '^[0-9a-f]{64}$') { throw 'Expected SHA256 is invalid.' }
    $file = Get-Item -LiteralPath $Path -Force
    if ($file.PSIsContainer -or ($file.Attributes -band [IO.FileAttributes]::ReparsePoint)) { throw 'Installer must be a regular file.' }
    if ((Get-FileHash -LiteralPath $Path -Algorithm SHA256).Hash.ToLowerInvariant() -cne $Sha256) { throw 'Installer SHA256 mismatch; nothing was executed.' }
}

function Invoke-FerrumDownload {
    param(
        [Parameter(Mandatory=$true)][uri]$Uri,
        [Parameter(Mandatory=$true)][string]$Destination,
        [Parameter(Mandatory=$true)][ValidateRange(1,[long]::MaxValue)][long]$ExpectedSize
    )
    $name = [IO.Path]::GetFileName($Destination)
    $activity = 'Downloading '+$name
    Write-Host ($activity+' ('+('{0:N1}' -f ($ExpectedSize / 1MB))+' MiB)...')
    # PowerShell 5.1's web cmdlet reports every read, which is expensive for a
    # large installer. Stream the same bytes with bounded progress updates.
    $ProgressPreference = 'Continue'
    $request = [Net.HttpWebRequest]::CreateHttp($Uri)
    $request.UserAgent = 'Ferrum-Windows-Installer'
    $request.Timeout = 20000
    $request.ReadWriteTimeout = 30000
    $response = $null; $inputStream = $null; $outputStream = $null
    $created = $false; $complete = $false
    $timer = [Diagnostics.Stopwatch]::StartNew()
    try {
        Write-Progress -Id 1 -Activity $activity -Status 'Connecting...' -PercentComplete 0
        $response = $request.GetResponse()
        if ($response.ContentLength -ge 0 -and $response.ContentLength -ne $ExpectedSize) {
            throw 'Downloaded release asset byte size differs from GitHub metadata.'
        }
        $inputStream = $response.GetResponseStream()
        $outputStream = [IO.File]::Open($Destination, [IO.FileMode]::CreateNew, [IO.FileAccess]::Write, [IO.FileShare]::None)
        $created = $true
        $buffer = New-Object byte[] 65536
        [long]$received = 0; [long]$lastProgress = -250; [long]$lastLog = 0
        $reportedPositive = $false
        while (($count = $inputStream.Read($buffer, 0, $buffer.Length)) -gt 0) {
            if ($count -gt ($ExpectedSize - $received)) { throw 'Downloaded release asset exceeds GitHub metadata byte size.' }
            $outputStream.Write($buffer, 0, $count)
            $received += $count
            $now = $timer.ElapsedMilliseconds
            $percent = [int][Math]::Floor(100.0 * $received / $ExpectedSize)
            $status = '{0:N1} / {1:N1} MiB ({2}%)' -f ($received / 1MB), ($ExpectedSize / 1MB), $percent
            # A short first read can still round down to 0%. Show the first
            # positive percentage even if the transfer finishes within 250 ms.
            if ((-not $reportedPositive -and $percent -gt 0) -or
                ($now - $lastProgress) -ge 250 -or $received -eq $ExpectedSize) {
                Write-Progress -Id 1 -Activity $activity -Status $status -PercentComplete $percent
                if ($percent -gt 0) { $reportedPositive = $true }
                $lastProgress = $now
            }
            # Also leave useful progress in redirected output and CI logs.
            if (($now - $lastLog) -ge 5000) {
                Write-Host ($name+': '+$status)
                $lastLog = $now
            }
        }
        if ($received -ne $ExpectedSize) { throw 'Downloaded release asset byte size differs from GitHub metadata.' }
        $outputStream.Flush()
        $complete = $true
        Write-Host ('Downloaded '+$name+' ('+$received+' bytes).')
    } catch {
        throw ('Download failed for '+$name+': '+$_.Exception.Message)
    } finally {
        if ($null -ne $outputStream) { $outputStream.Dispose() }
        if ($null -ne $inputStream) { $inputStream.Dispose() }
        if ($null -ne $response) { $response.Dispose() }
        $request.Abort()
        Write-Progress -Id 1 -Activity $activity -Completed
        if ($created -and -not $complete) { Remove-Item -LiteralPath $Destination -Force }
    }
}

function Invoke-FerrumDownloadWithFallback {
    param(
        [Parameter(Mandatory=$true)][uri]$Uri,
        [Parameter(Mandatory=$true)][uri]$FallbackUri,
        [Parameter(Mandatory=$true)][string]$Destination,
        [Parameter(Mandatory=$true)][ValidateRange(1,[long]::MaxValue)][long]$ExpectedSize
    )
    try {
        Invoke-FerrumDownload -Uri $Uri -Destination $Destination -ExpectedSize $ExpectedSize
    } catch {
        Write-Host ('CDN download unavailable: '+$_.Exception.Message)
        Write-Host 'Retrying the official GitHub release download...'
        Invoke-FerrumDownload -Uri $FallbackUri -Destination $Destination -ExpectedSize $ExpectedSize
    }
}

function Invoke-FerrumProcess {
    param([Parameter(Mandatory=$true)][string]$Program, [string[]]$Arguments = @())
    $quoted = @($Arguments | ForEach-Object {
        '"'+[regex]::Replace([regex]::Replace($_, '(\\*)"', '$1$1\"'), '(\\+)$', '$1$1')+'"'
    }) -join ' '
    $info = [Diagnostics.ProcessStartInfo]::new()
    $info.FileName = $Program
    $info.Arguments = $quoted
    $info.UseShellExecute = $false
    $info.RedirectStandardOutput = $true
    $info.RedirectStandardError = $true
    $process = [Diagnostics.Process]::new()
    $process.StartInfo = $info
    try {
        if (-not $process.Start()) { throw 'Could not start the requested program.' }
        $stdout = $process.StandardOutput.ReadToEndAsync()
        $stderr = $process.StandardError.ReadToEndAsync()
        $process.WaitForExit()
        $out = $stdout.GetAwaiter().GetResult()
        $err = $stderr.GetAwaiter().GetResult()
        if ($process.ExitCode -ne 0) { throw ('Program exited '+$process.ExitCode+': '+$Program+"`n"+$err) }
        return [pscustomobject]@{stdout=$out;stderr=$err;exit_code=$process.ExitCode}
    } finally { $process.Dispose() }
}

function Assert-FerrumHardware {
    param([Parameter(Mandatory=$true)][string]$Architecture, [Parameter(Mandatory=$true)][string]$GpuCsv)
    if ($Architecture -cne 'X64') { throw 'This installer supports native Windows x64 only.' }
    $match = [regex]::Match($GpuCsv.Trim(), '^8\.9\s*,\s*([0-9]+\.[0-9]+)$')
    if (-not $match.Success) { throw 'This release requires NVIDIA GPU 0 with CUDA compute capability 8.9 (sm89).' }
    # CUDA 12.4 Update 1 release notes, Table 3: Windows driver >=551.78.
    # Ferrum loads PTX; the lower CUDA 12.x minor-compatibility floor is insufficient.
    # https://docs.nvidia.com/cuda/archive/12.4.1/cuda-toolkit-release-notes/index.html
    # https://docs.nvidia.com/deploy/cuda-compatibility/minor-version-compatibility.html
    if ([version]$match.Groups[1].Value -lt [version]'551.78') { throw 'Update the NVIDIA driver to 551.78 or later: https://www.nvidia.com/drivers/ . CUDA Toolkit is not required.' }
}

function Get-FerrumWindowsArchitecture {
    # Windows PowerShell 5.1 can run on .NET Framework versions that do not
    # expose RuntimeInformation.OSArchitecture. Read the machine environment,
    # not the process environment (which describes x86 under WOW64).
    $nativeArchitecture = [Environment]::GetEnvironmentVariable('PROCESSOR_ARCHITECTURE', 'Machine')
    switch ($nativeArchitecture) {
        'AMD64' { return 'X64' }
        'x86' { return 'X86' }
        'ARM64' { return 'Arm64' }
        'ARM' { return 'Arm' }
        default { throw ('Cannot determine a supported native Windows architecture: '+$nativeArchitecture+'. This installer requires Windows x64.') }
    }
}

function Resolve-FerrumBackend {
    param([ValidateSet('auto','cpu','cuda')][string]$RequestedBackend = 'auto', [string]$Architecture, [string]$GpuCsv = '', [string]$ProbeError = '')
    if ($Architecture -cne 'X64') { throw 'This installer supports native Windows x64 only.' }
    if ($RequestedBackend -eq 'cpu') { return 'cpu' }
    try {
        if ($ProbeError) { throw $ProbeError }
        Assert-FerrumHardware -Architecture $Architecture -GpuCsv $GpuCsv
        return 'cuda'
    } catch {
        if ($RequestedBackend -eq 'cuda') { throw }
        Write-Host ('A compatible CUDA device is unavailable: '+$_.Exception.Message)
        Write-Host 'Selecting the CPU package. NVIDIA drivers and CUDA Toolkit are not required.'
        return 'cpu'
    }
}

function Get-FerrumNvidiaSmiCandidates {
    # WOW64 redirects System32 and the ProgramFiles special folder to their
    # 32-bit counterparts. Probe the native driver tools from either shell.
    $systemDirectory = if ([Environment]::Is64BitOperatingSystem -and -not [Environment]::Is64BitProcess) { 'Sysnative' } else { 'System32' }
    Join-Path ([Environment]::GetFolderPath('Windows')) ($systemDirectory+'\nvidia-smi.exe')
    $programFiles = [Environment]::GetEnvironmentVariable('ProgramW6432', 'Process')
    if (-not $programFiles) { $programFiles = [Environment]::GetFolderPath('ProgramFiles') }
    Join-Path $programFiles 'NVIDIA Corporation\NVSMI\nvidia-smi.exe'
}

function Add-FerrumProcessPath {
    param([Parameter(Mandatory=$true)][string]$Directory)
    if (-not [IO.Directory]::Exists($Directory) -or $Directory.Contains(';')) { throw 'Installed Ferrum directory is not a usable PATH entry.' }
    $key = $Directory.Replace('/','\').TrimEnd([char[]]@('\'))
    $current = [string][Environment]::GetEnvironmentVariable('Path','Process')
    $remaining = [Collections.Generic.List[string]]::new()
    foreach ($entry in $current.Split(';')) {
        if (-not [string]::Equals($entry.Replace('/','\').TrimEnd([char[]]@('\')), $key, [StringComparison]::OrdinalIgnoreCase)) { $remaining.Add($entry) }
    }
    # Inno owns the persistent user PATH. Update only this PowerShell process so
    # this installation wins over older executables without changing other entries.
    $next = $Directory.Replace('/','\').TrimEnd([char[]]@('\'))
    if ($next.EndsWith(':')) { $next += '\' }
    if ($current.Length -gt 0 -and $remaining.Count -gt 0) { $next += ';'+($remaining -join ';') }
    [Environment]::SetEnvironmentVariable('Path', $next, 'Process')
}

function Confirm-FerrumCommand {
    param([Parameter(Mandatory=$true)][string]$Program)
    $command = Get-Command -Name ferrum -ErrorAction SilentlyContinue
    $expected = [IO.Path]::GetFullPath($Program)
    if ($null -eq $command -or $command.CommandType -ne [System.Management.Automation.CommandTypes]::Application -or
        -not [string]::Equals([IO.Path]::GetFullPath($command.Path), $expected, [StringComparison]::OrdinalIgnoreCase)) {
        throw ("Ferrum is installed, but 'ferrum' resolves to another command in this PowerShell session. Your existing command was preserved. Use the installed executable directly: & '"+$expected.Replace("'","''")+"'")
    }
}

function Get-FerrumInstallDirectory {
    Join-Path ([Environment]::GetFolderPath('LocalApplicationData')) 'Programs\Ferrum'
}

function Test-FerrumInstalledRelease {
    param([Parameter(Mandatory=$true)][string]$Directory, [Parameter(Mandatory=$true)][object]$Release,
        [Parameter(Mandatory=$true)][string]$ExpectedVersion, [ValidateSet('cpu','cuda')][string]$SelectedBackend)
    # The installer already records an immutable payload inventory. Check its
    # bytes and backend, not just `ferrum --version` (the launcher is shared).
    try {
        $pointerPath = Join-Path $Directory 'current.json'
        $pointerFile = Get-Item -LiteralPath $pointerPath -Force
        if ($pointerFile.PSIsContainer -or ($pointerFile.Attributes -band [IO.FileAttributes]::ReparsePoint) -or $pointerFile.Length -gt 4096) { return $false }
        $pointerText = [IO.File]::ReadAllText($pointerPath)
        $pointer = $pointerText | ConvertFrom-Json
        if ($pointer.schema_version -ne 1 -or $pointer.version_dir -cnotmatch ('^'+[regex]::Escape($ExpectedVersion)+'-([0-9a-f]{64})$')) { return $false }
        $manifestHash = $Matches[1]
        $versions = Join-Path $Directory 'versions'
        $payload = Join-Path $versions $pointer.version_dir
        foreach ($path in @($Directory,$versions,$payload)) {
            $item = Get-Item -LiteralPath $path -Force
            if (-not $item.PSIsContainer -or ($item.Attributes -band [IO.FileAttributes]::ReparsePoint)) { return $false }
        }
        $manifestPath = Join-Path $payload 'ferrum-portable.json'
        Confirm-FerrumFile -Path $manifestPath -Sha256 $manifestHash
        $manifest = [IO.File]::ReadAllText($manifestPath) | ConvertFrom-Json
        if ($manifest.schema_version -ne 1 -or $manifest.build.version -cne $ExpectedVersion -or
            $manifest.backend -cne $SelectedBackend -or $manifest.target_triple -cne 'x86_64-pc-windows-msvc') { return $false }
        if ($SelectedBackend -eq 'cuda' -and $manifest.cuda_compute_capability -cne '89') { return $false }
        $names = @{'ferrum-portable.json'=$true}
        foreach ($file in $manifest.files) {
            $name = [string]$file.path
            if ($name -cnotmatch '^(?:licenses/)?[A-Za-z0-9][A-Za-z0-9._-]*$' -or $names.ContainsKey($name)) { return $false }
            $names[$name] = $true
            $path = Join-Path $payload $name
            $parent = Get-Item -LiteralPath ([IO.Path]::GetDirectoryName($path)) -Force
            if (-not $parent.PSIsContainer -or ($parent.Attributes -band [IO.FileAttributes]::ReparsePoint)) { return $false }
            if ((Get-Item -LiteralPath $path -Force).Length -ne [long]$file.size_bytes) { return $false }
            Confirm-FerrumFile -Path $path -Sha256 ([string]$file.sha256)
        }
        if (-not $names.ContainsKey('ferrum.exe')) { return $false }
        foreach ($item in Get-ChildItem -LiteralPath $payload -Force) {
            if ($item.Attributes -band [IO.FileAttributes]::ReparsePoint) { return $false }
            if ($item.PSIsContainer) {
                if ($item.Name -cne 'licenses') { return $false }
                foreach ($license in Get-ChildItem -LiteralPath $item.FullName -Force) {
                    if ($license.PSIsContainer -or ($license.Attributes -band [IO.FileAttributes]::ReparsePoint) -or
                        -not $names.ContainsKey('licenses/'+$license.Name)) { return $false }
                }
            } elseif (-not $names.ContainsKey($item.Name)) { return $false }
        }
        $launchers = @($Release.assets | Where-Object { [string]$_.name -ceq 'ferrum-windows-launcher-v1.exe' })
        if ($launchers.Count -ne 1 -or [string]$launchers[0].digest -cnotmatch '^sha256:([0-9a-f]{64})$') { return $false }
        $launcherHash = $Matches[1]
        $program = Join-Path $Directory 'ferrum.exe'
        if ((Get-Item -LiteralPath $program -Force).Length -ne [long]$launchers[0].size) { return $false }
        Confirm-FerrumFile -Path $program -Sha256 $launcherHash
        $result = Invoke-FerrumProcess -Program $program -Arguments @('--version')
        return $result.stdout.Trim() -ceq ('ferrum '+$ExpectedVersion) -and [IO.File]::ReadAllText($pointerPath) -ceq $pointerText
    } catch {
        # Incomplete, changed, older or unsupported layouts take the normal
        # verified installation path; they must never be called up to date.
        Write-Verbose ('Existing Ferrum installation could not be reused: '+$_.Exception.Message)
        return $false
    }
}

function Show-FerrumReady {
    param([Parameter(Mandatory=$true)][string]$Program)
    Add-FerrumProcessPath -Directory ([IO.Path]::GetDirectoryName($Program))
    Confirm-FerrumCommand -Program $Program
    Write-Host 'Ready in this terminal. Example (downloads the model on first use): ferrum run qwen3:0.6b'
    Write-Host 'To select another model, see: ferrum run --help'
}

function Install-FerrumSetup {
    param([Parameter(Mandatory=$true)][string]$SetupPath, [Parameter(Mandatory=$true)][string]$Sha256, [Parameter(Mandatory=$true)][string]$ExpectedVersion, [ValidateSet('cpu','cuda')][string]$SelectedBackend = 'cuda')
    $expected = ConvertTo-FerrumVersion -Value $ExpectedVersion
    Write-Host 'Verifying the downloaded installer...'
    Confirm-FerrumFile -Path $SetupPath -Sha256 $Sha256
    Write-Host 'Installing Ferrum for the current user...'
    $null = Invoke-FerrumProcess -Program $SetupPath -Arguments @('/VERYSILENT','/SUPPRESSMSGBOXES','/NORESTART','/SP-')
    $installed = Join-Path (Get-FerrumInstallDirectory) 'ferrum.exe'
    $result = Invoke-FerrumProcess -Program $installed -Arguments @('--version')
    if ($result.stdout.Trim() -cne ('ferrum '+$expected)) { throw 'Installed Ferrum version does not match the selected release.' }
    $label = if ($SelectedBackend -eq 'cpu') { 'CPU' } else { 'CUDA sm89' }
    Write-Host ('Installed Ferrum '+$expected+' (Windows x64, '+$label+').')
    Show-FerrumReady -Program $installed
}

function Install-FerrumRelease {
    param([string]$RequestedVersion = '', [ValidateSet('auto','cpu','cuda')][string]$RequestedBackend = 'auto')
    if ([Environment]::OSVersion.Platform -ne [PlatformID]::Win32NT) { throw 'This installer requires Windows.' }
    $architecture = Get-FerrumWindowsArchitecture
    if ($architecture -cne 'X64') { throw 'This installer supports native Windows x64 only.' }
    $gpuCsv = ''; $probeError = ''
    if ($RequestedBackend -ne 'cpu') {
        try {
            $candidates = @(Get-FerrumNvidiaSmiCandidates)
            $smi = @($candidates | Where-Object { Test-Path -LiteralPath $_ -PathType Leaf } | Select-Object -First 1)
            if ($smi.Count -eq 0) { throw 'NVIDIA driver tools were not found.' }
            $gpu = Invoke-FerrumProcess -Program $smi[0] -Arguments @('-i','0','--query-gpu=compute_cap,driver_version','--format=csv,noheader,nounits')
            $gpuCsv = $gpu.stdout
        } catch { $probeError = $_.Exception.Message }
    }
    $selectedBackend = Resolve-FerrumBackend -RequestedBackend $RequestedBackend -Architecture $architecture -GpuCsv $gpuCsv -ProbeError $probeError
    $endpoint = 'https://api.github.com/repos/sizzlecar/ferrum-infer-rs/releases/latest'
    if ($RequestedVersion) { $endpoint = 'https://api.github.com/repos/sizzlecar/ferrum-infer-rs/releases/tags/v'+(ConvertTo-FerrumVersion -Value $RequestedVersion) }
    [Net.ServicePointManager]::SecurityProtocol = [Net.ServicePointManager]::SecurityProtocol -bor [Net.SecurityProtocolType]::Tls12
    Write-Host 'Looking up the Ferrum release...'
    $release = Invoke-RestMethod -Uri $endpoint -Headers @{Accept='application/vnd.github+json';'User-Agent'='Ferrum-Windows-Installer'}
    $selected = Select-FerrumRelease -Release $release -RequestedVersion $RequestedVersion -SelectedBackend $selectedBackend
    $directory = Get-FerrumInstallDirectory
    if (Test-FerrumInstalledRelease -Directory $directory -Release $release -ExpectedVersion $selected.version -SelectedBackend $selectedBackend) {
        Write-Host ('Ferrum '+$selected.version+' ('+$selectedBackend+') is already installed and verified. No download is needed.')
        Show-FerrumReady -Program (Join-Path $directory 'ferrum.exe')
        return
    }
    $temporary = Join-Path ([IO.Path]::GetTempPath()) ('Ferrum-install-'+[Guid]::NewGuid().ToString('N'))
    $null = [IO.Directory]::CreateDirectory($temporary)
    try {
        foreach ($asset in @($selected.setup,$selected.checksum)) {
            $destination = Join-Path $temporary $asset.name
            Invoke-FerrumDownloadWithFallback -Uri $asset.cdn_url -FallbackUri $asset.url -Destination $destination -ExpectedSize $asset.size
        }
        $checksumPath = Join-Path $temporary $selected.checksum.name
        if ((Get-Item -LiteralPath $checksumPath).Length -gt 4096) { throw 'Installer checksum file is unexpectedly large.' }
        $sha = ConvertFrom-FerrumChecksum -Text ([IO.File]::ReadAllText($checksumPath)) -AssetName $selected.setup.name
        Install-FerrumSetup -SetupPath (Join-Path $temporary $selected.setup.name) -Sha256 $sha -ExpectedVersion $selected.version -SelectedBackend $selectedBackend
    } finally { Remove-Item -LiteralPath $temporary -Recurse -Force }
}

# Dot-sourcing exposes the same product functions for Rust-driven contract tests.
if ($MyInvocation.InvocationName -ne '.') { Install-FerrumRelease -RequestedVersion $Version -RequestedBackend $Backend }
