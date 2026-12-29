#!/bin/sh
# Matplotlib needs a writable copy of its font cache. Then wait for a job.
cp -r /app/mpl /tmp/mpl
exec python /app/worker/warm.py
