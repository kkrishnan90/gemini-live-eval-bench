#!/usr/bin/env python3
import json
import os
import sys
import wave
from pathlib import Path
import httpx
import numpy as np
from google.cloud import storage

from eval_metrics.perceptual import (
    evaluate_perceptual_realism,
    audit_audio_forensics,
    read_wav_mono,
)
from eval_metrics.replay import replay_trial

API_BASE = "https://gemini-live-eval-api-1018963165306.us-central1.run.app"

def main():
    client = httpx.Client(base_url=API_BASE, timeout=60.0)
    resp = client.get("/runs")
    runs = resp.json()
    print(f"Total runs: {len(runs)}")
    for r in runs:
        print(f"Run: {r['run_id']} | States: {r['states']}")

    # Find the latest active or completed run
    target_run = None
    for r in runs:
        states = r["states"]
        if states.get("scored", 0) > 0 or states.get("running", 0) > 0 or states.get("completed", 0) > 0:
            target_run = r["run_id"]
            break

    if not target_run and runs:
        target_run = runs[0]["run_id"]

    print(f"\nAnalyzing Run: {target_run}")

    storage_client = storage.Client(project="account-pocs")
    bucket = storage_client.bucket("gemini-live-eval-artifacts-account-pocs")
    prefix = f"trials/{target_run}/"
    blobs = list(bucket.list_blobs(prefix=prefix))
    print(f"Found {len(blobs)} artifact blobs in GCS for {target_run}")

    if not blobs:
        print("No artifact blobs in GCS yet. Checking all runs in GCS...")
        all_blobs = list(bucket.list_blobs(prefix="trials/", max_results=100))
        trial_prefixes = sorted(set("/".join(b.name.split("/")[:2]) for b in all_blobs))
        print("Available trial runs in GCS:", trial_prefixes)
        if trial_prefixes:
            target_run = trial_prefixes[-1].split("/")[1]
            prefix = f"trials/{target_run}/"
            blobs = list(bucket.list_blobs(prefix=prefix))
            print(f"Falling back to latest GCS run: {target_run} ({len(blobs)} blobs)")

    dest_dir = Path(f"/tmp/playback_audit/{target_run}")
    dest_dir.mkdir(parents=True, exist_ok=True)
    for b in blobs:
        rel = b.name[len(prefix):]
        p = dest_dir / rel
        p.parent.mkdir(parents=True, exist_ok=True)
        b.download_to_filename(str(p))
        print(f"  Downloaded: {rel} ({p.stat().st_size} bytes)")

    # Find all trial directories
    trial_dirs = [d for d in dest_dir.glob("*") if d.is_dir()]
    print(f"\nFound {len(trial_dirs)} trial directories in {dest_dir}")

    for tdir in trial_dirs:
        trial_name = tdir.name
        print(f"\n========================================================")
        print(f" AUDIT FOR TRIAL: {trial_name}")
        print(f"========================================================")

        playback_wav = tdir / "playback.wav"
        user_wav = tdir / "user.wav"
        agent_wav = tdir / "agent.wav"
        bus_events_file = tdir / "bus_events.jsonl"
        metrics_file = tdir / "metrics.json"

        if metrics_file.exists():
            print("\n--- METRICS SUMMARY ---")
            metrics = json.loads(metrics_file.read_text())
            print(json.dumps(metrics, indent=2))

        if bus_events_file.exists():
            print("\n--- BUS EVENTS & TURNS ---")
            events = [json.loads(line) for line in bus_events_file.read_text().splitlines() if line.strip()]
            print(f"Total bus events: {len(events)}")
            for e in events:
                etype = e.get("event") or e.get("type")
                ts = e.get("ts_ms") or e.get("timestamp_ms") or e.get("t_ms", 0)
                detail = {k: v for k, v in e.items() if k not in ("event", "type", "ts_ms", "timestamp_ms", "t_ms")}
                print(f"  [{ts:8.1f} ms] {etype:25s} {detail}")

        if playback_wav.exists():
            print("\n--- ACOUSTIC & PLAYBACK FORENSICS ---")
            data, sr = read_wav_mono(playback_wav)
            duration_s = len(data) / sr
            rms = np.sqrt(np.mean(data**2))
            rms_dbfs = 20 * np.log10(rms + 1e-12)
            peak = np.max(np.abs(data))
            peak_dbfs = 20 * np.log10(peak + 1e-12)
            print(f"Playback audio duration: {duration_s:.2f} s ({len(data)} samples @ {sr} Hz)")
            print(f"Playback RMS: {rms_dbfs:.2f} dBFS | Peak: {peak_dbfs:.2f} dBFS")

            # Forensics
            forensics = audit_audio_forensics(playback_wav)
            print("Forensics check:", forensics)

            # Perceptual realism suite
            eva_p = evaluate_perceptual_realism(tdir)
            print("\n--- EVA-P PERCEPTUAL REALISM METRICS ---")
            print(f"Composite EVA-P Score: {eva_p.composite_score:.4f}")
            print(f"  - PEI (Prosodic Entrainment Index):       {eva_p.pei:.4f}")
            print(f"  - BAP (Biological Acoustic Presence):     {eva_p.bap:.4f}")
            print(f"  - MTNS (Micro-Timing Naturalness Score):  {eva_p.mtns:.4f}")
            print(f"  - VAI (Vocoder Artifact Index):           {eva_p.vai:.4f}")

if __name__ == "__main__":
    main()
