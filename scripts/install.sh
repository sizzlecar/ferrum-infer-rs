#!/bin/sh
# Install verified official release bytes into the current user's directory.
set -eu
LC_ALL=C
export LC_ALL

die() { printf 'Ferrum installer: %s\n' "$*" >&2; exit 1; }
note() { printf '%s\n' "$*" >&2; }
checksum() {
    if command -v sha256sum >/dev/null 2>&1; then sha256sum "$1" | awk '{print $1}'
    else shasum -a 256 "$1" | awk '{print $1}'; fi
}
read_checksum() {
    awk -v name="$2" 'NR == 1 && NF == 2 && $2 == name && length($1) == 64 && $1 !~ /[^0-9a-f]/ {hash=$1} END {if(NR != 1 || hash == "") exit 1; print hash}' "$1"
}
detect_cuda_arch() {
    # WSL can expose the driver utility outside PATH. Prefer PATH when present;
    # a failed query must not turn into a GPU-name or architecture guess.
    if smi=$(command -v nvidia-smi 2>/dev/null); then :
    elif [ -f "$1" ] && [ -x "$1" ]; then smi=$1
    else return 1; fi
    caps=$("$smi" --query-gpu=compute_cap --format=csv,noheader 2>/dev/null) || return 1
    printf '%s\n' "$caps" | awk '
        {gsub(/^[[:space:]]+|[[:space:]]+$/, "")
         if (($0 != "8.9" && $0 != "12.0") || (n > 0 && $0 != cap)) {bad=1; exit}
         cap=$0; n++}
        END {if (bad || n == 0) exit 1; print (cap == "8.9" ? "sm89" : "sm120")}'
}
source_host() {
    # Report the requested source, never mirror credentials or signed redirect URLs.
    authority=${1#*://}
    authority=${authority%%/*}
    printf '%s' "${authority##*@}"
}
transfer_error() {
    # A transfer can still time out after receiving HTTP 200. Only curl's
    # --fail exit code identifies an HTTP failure.
    case "$2:$3" in
        5:*|6:*) reason='DNS lookup failed. Check the host and proxy DNS settings.';;
        7:*) reason='Connection failed. Check the network and proxy settings.';;
        18:*) reason='Incomplete download. The server closed the transfer early.';;
        23:*) reason='Cannot write the download. Check free space and permissions.';;
        28:*) reason='Download timed out. Check the connection and proxy settings.';;
        35:*|60:*) reason='TLS verification or handshake failed. Check the certificate and local trust store.';;
        22:404) reason='HTTP 404. Check the version and filename at this source.';;
        22:5??) reason="HTTP $3 server error. Retry later.";;
        22:*) reason="HTTP $3. Check access to this source.";;
        *) reason="Transfer failed (curl exit $2). Check the curl error above.";;
    esac
    note "Ferrum installer: ${1##*/} from $(source_host "$1") failed. $reason"
}
transfer() {
    # Leave curl's write-out available for release transfer receipts. Response
    # headers stay in the private download directory until installer cleanup.
    if curl --fail --show-error --progress-bar --location --retry 2 --connect-timeout 20 \
        --max-time 600 --retry-max-time 600 --proto "$protocols" --proto-redir '=https' \
        --dump-header "$2.headers" "$1" -o "$2"; then
        downloaded_from=$(source_host "$1")
    else
        curl_exit=$?
        http_code=
        if [ "$curl_exit" = 22 ] && [ -f "$2.headers" ]; then
            http_code=$(awk '/^HTTP\// {code=$2; sub(/\r$/, "", code)} END {print code}' "$2.headers")
        fi
        transfer_error "$1" "$curl_exit" "$http_code"
        return 1
    fi
}
download_failed() {
    die "Retry the installer or use a trusted mirror with --version ${version:-VERSION} --release-base-url URL."
}
download() {
    note "Downloading ${1##*/}..."
    if ! transfer "$1" "$2"; then
        [ -n "${3:-}" ] || download_failed
        note 'CDN download unavailable; retrying the official GitHub release download...'
        transfer "$3" "$2" || download_failed
    fi
    note "Downloaded ${1##*/}."
}
download_release() {
    if [ "$use_cdn" = yes ]; then
        download "https://ferrum.pandaailabs.com/downloads/v$version/$1" "$2" "$release_base/v$version/$1"
    else
        download "$release_base/v$version/$1" "$2"
    fi
}
cleanup() {
    if [ -n "$work" ]; then rm -rf "$work"; fi
    if [ "$locked" = yes ]; then rm -f "$lock/pid"; rmdir "$lock"; fi
}
prepare() {
    asset="ferrum-$platform"
    [ "$backend" != cuda ] || asset="$asset-cuda-$cuda_arch"
    if [ "$platform" = macos-aarch64 ] && [ "$backend" = cpu ]; then asset="$asset-cpu"; fi
    asset="$asset.tar.gz"
    note "Checking Ferrum $version ($backend, $platform)..."
    download_release "$asset.sha256" "$work/asset.sha256"
    archive_checksum_from=$downloaded_from
    asset_hash=$(read_checksum "$work/asset.sha256" "$asset") || die "Invalid archive checksum file $asset.sha256 from $archive_checksum_from. Verify the source and retry."
    download_release "$asset.binary.sha256" "$work/binary.sha256"
    binary_checksum_from=$downloaded_from
    binary_hash=$(read_checksum "$work/binary.sha256" ferrum) || die "Invalid binary checksum file $asset.binary.sha256 from $binary_checksum_from. Verify the source and retry."
    printf '%s\n' LICENSE README.md ferrum > "$work/expected"
    [ "$backend" != cuda ] || printf '%s\n' CUDA-BUILD.txt >> "$work/expected"
    destination="$root/releases/$version-$backend-$binary_hash"
    reused=no
    if [ -e "$destination" ] || [ -L "$destination" ]; then
        [ ! -L "$destination" ] && [ -d "$destination" ] || die 'Existing version path was replaced'
        while IFS= read -r member; do
            [ ! -L "$destination/$member" ] && [ -f "$destination/$member" ] || die "Existing version file is missing or was replaced: $member"
        done < "$work/expected"
        for member in .binary.sha256 .asset.sha256; do
            [ ! -L "$destination/$member" ] && [ -f "$destination/$member" ] || die 'Existing version ownership checksum was replaced'
        done
        [ "$(read_checksum "$destination/.binary.sha256" ferrum)" = "$binary_hash" ] || die 'Existing version ownership checksum differs'
        [ "$(read_checksum "$destination/.asset.sha256" "$asset")" = "$asset_hash" ] || die 'Published archive differs from the installed release; existing files were preserved'
        [ "$(checksum "$destination/ferrum")" = "$binary_hash" ] || die 'Existing managed binary was edited; it was preserved'
        unpack=$destination
        reused=yes
        check_runtime
        return
    fi
    note "Downloading Ferrum $version ($backend, $platform)..."
    download_release "$asset" "$work/$asset"
    note 'Verifying the downloaded release...'
    [ "$(checksum "$work/$asset")" = "$asset_hash" ] || die "Archive SHA-256 mismatch for $asset from $downloaded_from (checksum from $archive_checksum_from). Verify the release source before retrying."
    tar -tzf "$work/$asset" > "$work/members" || die 'Cannot list release archive'
    sort "$work/members" > "$work/members.sorted"
    sort "$work/expected" > "$work/expected.sorted"
    cmp -s "$work/members.sorted" "$work/expected.sorted" || die 'Unexpected or duplicate archive member'
    tar -tvzf "$work/$asset" > "$work/member-types" || die 'Cannot inspect archive member types'
    awk 'substr($0,1,1) != "-" {exit 1}' "$work/member-types" || die 'Archive members must be regular files'
    unpack="$work/payload-$backend"
    mkdir "$unpack"
    # Write only the approved flat names, without restoring owners or permissions.
    while IFS= read -r member; do
        tar -xOzf "$work/$asset" "$member" > "$unpack/$member" || die "Cannot extract $member"
    done < "$work/expected"
    [ "$(checksum "$unpack/ferrum")" = "$binary_hash" ] || die "Binary SHA-256 mismatch for ferrum in $asset from $downloaded_from (checksum from $binary_checksum_from). Verify the release source before retrying."
    chmod 755 "$unpack/ferrum"
    check_runtime
}
check_runtime() {
    runtime_ok=no
    if actual_version=$("$unpack/ferrum" --version 2> "$work/runtime-error"); then
        [ "$actual_version" = "ferrum $version" ] || die 'Release binary version differs from requested release'
        runtime_ok=yes
    else
        cat "$work/runtime-error" >&2
        note "The verified $asset binary could not start on this host."
        if [ "$backend" = cuda ]; then
            note "Check the NVIDIA driver and the CUDA runtime libraries required by Ferrum $version ($cuda_arch), then retry with --backend cuda."
        fi
    fi
}
profile_check() {
    [ ! -L "$1" ] || die "Refusing to edit a symlinked shell profile: $1"
    [ ! -e "$1" ] || [ -f "$1" ] || die "Shell profile is not a regular file: $1"
    if [ -f "$1" ] && grep -Fq '# >>> Ferrum installer PATH >>>' "$1"; then
        [ "$(grep -Fxc '# >>> Ferrum installer PATH >>>' "$1")" = 1 ] && \
        [ "$(grep -Fxc '. "$HOME/.local/share/ferrum/installer/env"' "$1")" = 1 ] && \
        [ "$(grep -Fxc '# <<< Ferrum installer PATH <<<' "$1")" = 1 ] \
            || die "Ferrum's PATH fragment was edited; preserve it and configure PATH manually: $1"
    fi
}
profile_add() {
    if [ -f "$1" ] && grep -Fq '# >>> Ferrum installer PATH >>>' "$1"; then return; fi
    printf '\n%s\n%s\n%s\n' '# >>> Ferrum installer PATH >>>' \
        '. "$HOME/.local/share/ferrum/installer/env"' '# <<< Ferrum installer PATH <<<' >> "$1"
}
main() {
    backend=auto; requested=auto; version=latest; modify_path=yes; use_cdn=yes
    release_base=https://github.com/sizzlecar/ferrum-infer-rs/releases/download
    while [ "$#" -gt 0 ]; do
        case "$1" in
            --backend|--version|--release-base-url)
                [ "$#" -ge 2 ] || die "Missing value for $1"
                case "$1" in --backend) backend=$2;; --version) version=${2#v};; --release-base-url) release_base=${2%/}; use_cdn=no;; esac
                shift 2;;
            --no-modify-path) modify_path=no; shift;;
            --help|-h)
                printf '%s\n' 'Usage: sh install.sh [--backend auto|cpu|metal|cuda] [--version VERSION]' \
                    '  --no-modify-path       Leave shell profiles untouched' \
                    '  --release-base-url URL  Trusted release mirror (vVERSION/asset layout, requires --version)' \
                    'Installs to ~/.local/bin; preserves unmanaged Ferrum installations.' \
                    'Repeat to update; intact versions skip package downloads. Running processes keep their version.' \
                    'Linux CUDA selects sm89 (compute capability 8.9) or sm120 (12.0).' \
                    'All visible GPUs must match; install the NVIDIA driver and the selected package CUDA/NCCL runtimes.'
                return;;
            *) die "Unknown option: $1";;
        esac
    done
    requested=$backend
    case "$backend" in auto|cpu|metal|cuda) ;; *) die 'Backend must be auto, cpu, metal, or cuda';; esac
    case "${HOME:-}" in /*) ;; *) die 'HOME must be an absolute user directory';; esac
    case "$HOME" in *:*|*'
'*) die 'HOME cannot contain a PATH separator or newline';; esac
    for tool in curl tar awk sort cmp grep sed uname mktemp readlink; do command -v "$tool" >/dev/null 2>&1 || die "Required command is missing: $tool"; done
    command -v sha256sum >/dev/null 2>&1 || command -v shasum >/dev/null 2>&1 || die 'sha256sum or shasum is required'
    protocols='=https'
    case "$release_base" in
        https://*) ;;
        http://127.0.0.1:*|http://localhost:*)
            printf '%s\n' "$release_base" | grep -Eq '^http://(127\.0\.0\.1|localhost):[0-9]+(/[A-Za-z0-9._/-]*)?$' || die 'Invalid loopback mirror URL'
            protocols='=http,https';;
        *) die 'Release mirror must use HTTPS (HTTP is allowed only for explicit loopback testing)';;
    esac
    if [ "$version" = latest ]; then
        [ "$release_base" = https://github.com/sizzlecar/ferrum-infer-rs/releases/download ] || die 'An explicit mirror requires --version'
        note 'Looking up the latest Ferrum release...'
        latest_url=https://github.com/sizzlecar/ferrum-infer-rs/releases/latest
        if latest=$(curl --fail --silent --show-error --location --head --connect-timeout 20 --max-time 60 \
            --proto '=https' --proto-redir '=https' --output /dev/null --write-out '%{http_code} %{url_effective}' "$latest_url"); then
            latest=${latest#* }
        else
            transfer_error "$latest_url" "$?" "${latest%% *}"
            die 'Cannot resolve latest release. Retry or specify --version VERSION with an optional trusted --release-base-url URL.'
        fi
        case "$latest" in https://github.com/sizzlecar/ferrum-infer-rs/releases/tag/v*) version=${latest##*/v};; *) die 'Unexpected latest release redirect';; esac
    fi
    printf '%s\n' "$version" | grep -Eq '^(0|[1-9][0-9]*)\.(0|[1-9][0-9]*)\.(0|[1-9][0-9]*)$' || die 'Version must be a formal MAJOR.MINOR.PATCH release'
    os=$(uname -s); arch=$(uname -m)
    case "$os/$arch" in
        Darwin/arm64|Darwin/aarch64)
            platform=macos-aarch64
            metal_supported=no
            if [ "$backend" != cpu ] && command -v system_profiler >/dev/null 2>&1; then
                if displays=$(system_profiler SPDisplaysDataType -json 2>/dev/null); then
                    if printf '%s\n' "$displays" | grep -Eq '"spdisplays_(mtlgpufamilysupport|metal)"[[:space:]]*:[[:space:]]*"spdisplays_(metal[0-9]+|supported)"'; then metal_supported=yes; fi
                fi
            fi
            case "$backend" in
                auto) if [ "$metal_supported" = yes ]; then backend=metal; else backend=cpu; note 'No supported Metal GPU was detected; selecting the CPU package.'; fi;;
                metal) [ "$metal_supported" = yes ] || die 'Metal requires a supported GPU reported by macOS';;
                cpu) ;; *) die 'CUDA is unavailable on Apple Silicon macOS';;
            esac;;
        Linux/x86_64|Linux/amd64)
            platform=linux-x86_64
            cuda_arch=
            if [ "$backend" != cpu ]; then
                cuda_arch=$(detect_cuda_arch /usr/lib/wsl/lib/nvidia-smi) || cuda_arch=
            fi
            case "$backend" in
                auto) if [ -n "$cuda_arch" ]; then backend=cuda; else backend=cpu; note 'No uniform supported CUDA capability detected. Selecting the CPU package.'; fi;;
                cuda) [ -n "$cuda_arch" ] || die 'CUDA releases require all visible GPUs to report the same supported compute capability: 8.9 (sm89) or 12.0 (sm120)';;
                cpu) ;; *) die 'Metal is available only on Apple Silicon macOS';;
            esac;;
        *) die "No official binary for $os/$arch";;
    esac
    root="$HOME/.local/share/ferrum/installer"; bindir="$HOME/.local/bin"; binary="$bindir/ferrum"
    active=$(command -v ferrum 2>/dev/null || :)
    [ -z "$active" ] || [ "$active" = "$binary" ] || die "Existing Ferrum is managed elsewhere ($active); it was not changed"
    [ ! -L "$bindir" ] || die 'Refusing a symlinked ~/.local/bin directory'
    previous_link=
    if [ -e "$binary" ] || [ -L "$binary" ]; then
        [ -L "$binary" ] || die "Unmanaged binary already exists: $binary"
        current=$(readlink "$binary")
        case "$current" in "$root"/releases/*/ferrum) ;; *) die "Unmanaged Ferrum link already exists: $binary";; esac
        current_dir=${current%/ferrum}; current_name=${current_dir##*/}
        [ "$current_dir" = "$root/releases/$current_name" ] && [ "$current_name" != .. ] && [ "$current_name" != . ] || die 'Invalid managed installation path'
        [ ! -L "$current_dir" ] && [ ! -L "$current" ] && [ -f "$current" ] || die 'Managed installation was replaced'
        old_hash=$(read_checksum "$current_dir/.binary.sha256" ferrum) || die 'Missing ownership checksum; existing binary preserved'
        [ "$(checksum "$current")" = "$old_hash" ] || die 'Existing managed binary was edited; it was preserved'
        previous_link=$current
    fi
    profile_a=; profile_b=
    if [ "$modify_path" = yes ]; then
        shell_name=${SHELL:-}
        case "${shell_name##*/}" in
            zsh) profile_a="$HOME/.zshrc";;
            bash)
                profile_a="$HOME/.bashrc"
                if [ -e "$HOME/.bash_profile" ]; then profile_b="$HOME/.bash_profile"
                elif [ -e "$HOME/.bash_login" ]; then profile_b="$HOME/.bash_login"
                else profile_b="$HOME/.profile"; fi;;
            sh|dash|'') profile_a="$HOME/.profile";;
            *) die 'This shell requires manual PATH setup; pass --no-modify-path';;
        esac
        profile_check "$profile_a"
        [ -z "$profile_b" ] || profile_check "$profile_b"
    fi
    if [ -e "$root" ] || [ -L "$root" ]; then
        [ ! -L "$root" ] && [ -d "$root" ] && [ "$(cat "$root/.owner" 2>/dev/null)" = ferrum-unix-installer-v1 ] || die 'Existing installer directory is not owned by this installer'
    else
        mkdir -p "$HOME/.local/share/ferrum"
        mkdir "$root"
        printf '%s\n' ferrum-unix-installer-v1 > "$root/.owner"
    fi
    lock="$root/.lock"; locked=no; work=
    mkdir "$lock" 2>/dev/null || die "Another or interrupted installer owns $lock; inspect its pid before retrying"
    locked=yes; printf '%s\n' "$$" > "$lock/pid"
    trap cleanup EXIT
    trap 'exit 1' HUP INT TERM
    [ ! -L "$root/releases" ] || die 'Managed releases directory was replaced by a symlink'
    work=$(mktemp -d "$root/download.XXXXXXXX")
    prepare
    if [ "$runtime_ok" != yes ]; then
        if [ "$requested" = auto ] && [ "$backend" != cpu ]; then
            note "$backend binary could not start with installed runtimes; selecting CPU."
            backend=cpu; prepare
        fi
        [ "$runtime_ok" = yes ] || die 'The release binary cannot start on this host; no installed binary was replaced'
    fi
    mkdir -p "$root/releases" "$bindir"
    if [ "$reused" != yes ]; then
        [ ! -e "$destination" ] && [ ! -L "$destination" ] || die 'Another installation appeared during download; it was preserved'
        cp "$work/binary.sha256" "$unpack/.binary.sha256"
        cp "$work/asset.sha256" "$unpack/.asset.sha256"
        mv "$unpack" "$destination"
    fi
    cat > "$work/env" <<'ENV'
# Managed by the Ferrum user installer.
case ":${PATH-}:" in
    *":$HOME/.local/bin:"*) ;;
    *) export PATH="$HOME/.local/bin${PATH:+:$PATH}" ;;
esac
ENV
    [ ! -L "$root/env" ] || die 'Managed environment file was replaced by a symlink'
    if [ -e "$root/env" ]; then cmp -s "$work/env" "$root/env" || die 'Managed environment file was edited; it was preserved'; fi
    if [ -n "$previous_link" ]; then
        [ -L "$binary" ] && [ "$(readlink "$binary")" = "$previous_link" ] && [ "$(checksum "$previous_link")" = "$old_hash" ] || die 'Existing installation changed during download; no replacement attempted'
    else
        [ ! -e "$binary" ] && [ ! -L "$binary" ] || die 'Another installation appeared during download; it was preserved'
    fi
    if [ "$modify_path" = yes ]; then profile_check "$profile_a"; [ -z "$profile_b" ] || profile_check "$profile_b"; fi
    mv -f "$work/env" "$root/env"
    # Finish fallible profile writes before committing the new launch target.
    if [ "$modify_path" = yes ]; then profile_add "$profile_a"; [ -z "$profile_b" ] || profile_add "$profile_b"; fi
    if [ "$previous_link" = "$destination/ferrum" ]; then
        note "Ferrum $version ($backend) is already installed and verified. No package download is needed."
    else
        ln -s "$destination/ferrum" "$work/ferrum-link"
        mv -f "$work/ferrum-link" "$binary"
        note "Installed ferrum $version ($backend) at $binary"
        note 'Running Ferrum processes keep their current version. New launches use this version.'
    fi
    note 'Open a new terminal, or run: . "$HOME/.local/share/ferrum/installer/env"'
}
main "$@"
