const tracker = document.querySelector('[data-status]');
const progress = tracker.querySelector('progress');
const label = tracker.querySelector('#progress-label');

async function updateRun() {
  try {
    const response = await fetch(tracker.dataset.status);
    if (response.ok) {
      const status = await response.json();
      if (!status.active) {
        location.reload();
        return;
      }
      progress.value = status.finished;
      label.textContent = `${status.finished} di ${status.total} racconti elaborati`;
      for (const job of status.jobs) {
        const text = tracker.querySelector(`[data-job="${job.number}"]`);
        if (text) text.textContent = job.label;
      }
    }
  } catch {
    // The next check can recover from a temporary connection failure.
  }
  setTimeout(updateRun, 2500);
}

setTimeout(updateRun, 2500);
