#!/usr/bin/env bash
# manual_zone/scratch/memory_log.sh
# Logs memory once a minute while runs share Cuddles with the GAMs. Written
# after the crash of 2026-12-29 (NOTES): Windows recorded a hard stop and no
# cause, so if the machine freezes again the last lines show whether memory
# ran out. It also shows how the GAMs' memory moves over a day.
#
# Columns:
#   windows_free_gb  Windows' free physical memory (of 256 GB)
#   r_gb             all R processes (the GAMs: Rscript, Rterm, R, rsession)
#   wsl_vm_gb        WSL's virtual machine as Windows sees it (vmmemWSL)
#   wsl_used_gb      inside WSL: memory programs use (our runs)
#   wsl_cache_gb     inside WSL: file cache, which Windows can't take back quickly
#
# Usage, from the repo folder:  nohup setsid bash manual_zone/scratch/memory_log.sh > /dev/null 2>&1 &
# Output: runs/scratch_memory_log.csv (appended to). Stop it with kill <its process id>.

log=runs/scratch_memory_log.csv
[ -f "$log" ] || echo "time,windows_free_gb,r_gb,wsl_vm_gb,wsl_used_gb,wsl_cache_gb" > "$log"

# One PowerShell call a minute (about a second of one core). FreePhysicalMemory
# is in KB, so /1MB gives GB; WorkingSet64 is in bytes, so /1GB gives GB
windows_command='$os = Get-CimInstance Win32_OperatingSystem
$r = (Get-Process -Name R,Rscript,Rterm,rsession -ErrorAction SilentlyContinue | Measure-Object WorkingSet64 -Sum).Sum
$vm = (Get-Process -Name vmmemWSL,vmmem -ErrorAction SilentlyContinue | Measure-Object WorkingSet64 -Sum).Sum
"{0:F1},{1:F1},{2:F1}" -f ($os.FreePhysicalMemory/1MB), ($r/1GB), ($vm/1GB)'

while true; do
    windows=$(powershell.exe -NoProfile -Command "$windows_command" 2>/dev/null | tr -d '\r')
    wsl=$(free -m | awk '/^Mem:/ {printf "%.1f,%.1f", $3/1024, $6/1024}')
    echo "$(date '+%Y-%m-%d %H:%M:%S'),${windows:-,,},${wsl}" >> "$log"
    sleep 60
done
