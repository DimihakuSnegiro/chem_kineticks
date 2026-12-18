param([switch] $Migrate)
$ErrorActionPreference = 'Stop'
$root = (Resolve-Path -LiteralPath (Join-Path $PSScriptRoot '..')).Path
$entries = Get-Content -Raw -LiteralPath (Join-Path $root 'docs/layout_aliases.json') | ConvertFrom-Json
function Get-WorkspacePath([string] $relative) {
    $path = [IO.Path]::GetFullPath((Join-Path $root $relative))
    if (!$path.StartsWith($root + [IO.Path]::DirectorySeparatorChar, [StringComparison]::OrdinalIgnoreCase)) {
        throw "Path outside workspace: $path"
    }
    return $path
}
foreach ($entry in $entries) {
    $old = Get-WorkspacePath $entry.alias
    $target = Get-WorkspacePath $entry.canonical
    if ($Migrate -and (Test-Path -LiteralPath $old) -and !(Test-Path -LiteralPath $target)) {
        $item = Get-Item -LiteralPath $old -Force
        if ($item.LinkType -or $item.FullName -ne $old) { throw "Unexpected migration source: $old" }
        New-Item -ItemType Directory -Force -Path (Split-Path -Parent $target) | Out-Null
        Move-Item -LiteralPath $old -Destination $target
    }
    if (!(Test-Path -LiteralPath $target)) { throw "Missing canonical path: $target" }
    if (!(Test-Path -LiteralPath $old)) {
        New-Item -ItemType Directory -Force -Path (Split-Path -Parent $old) | Out-Null
        $type = if ($entry.kind -eq 'directory') { 'Junction' } else { 'HardLink' }
        New-Item -ItemType $type -Path $old -Target $target | Out-Null
    }
}
