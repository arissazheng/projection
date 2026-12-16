for (const group of document.querySelectorAll('.switch:not(.chapters)')) {
  group.addEventListener('click', (event) => {
    const button = event.target.closest('button[data-image]');
    if (!button || button.getAttribute('aria-pressed') === 'true') return;
    const image = document.getElementById(button.dataset.for);
    image.src = button.dataset.image;
    image.alt = button.dataset.alt;
    for (const other of group.querySelectorAll('button')) {
      other.setAttribute('aria-pressed', String(other === button));
    }
  });
}

const demo = document.querySelector('#demo-video');
let requestedTime;
let bufferedSource;

function canSeekTo(time) {
  for (let index = 0; index < demo.seekable.length; index++) {
    if (demo.seekable.start(index) <= time && demo.seekable.end(index) > time) return true;
  }
  return false;
}

async function bufferDemo() {
  const response = await fetch(demo.querySelector('source').src);
  if (!response.ok) throw new Error('Could not download the demo.');
  const url = URL.createObjectURL(await response.blob());
  const metadata = new Promise((resolve, reject) => {
    demo.addEventListener('loadedmetadata', resolve, { once: true });
    demo.addEventListener('error', reject, { once: true });
  });
  demo.src = url;
  await metadata;
}

for (const chapter of document.querySelectorAll('.chapters button')) {
  chapter.addEventListener('click', async () => {
    const time = Number(chapter.dataset.time);
    requestedTime = time;
    try {
      // Some static hosts serve the whole file without supporting seeks.
      if (!canSeekTo(time)) {
        bufferedSource ??= bufferDemo();
        await bufferedSource;
      }
      if (requestedTime !== time) return;
      demo.currentTime = time;
      await demo.play();
    } catch {
      // The native play and scrub controls remain available.
    }
  });
}

const walkthrough = document.querySelector('#walkthrough-frame');
for (const link of document.querySelectorAll('[data-walkthrough]')) {
  link.addEventListener('click', event => {
    if (event.ctrlKey || event.metaKey || event.altKey || event.shiftKey) return;
    event.preventDefault();
    const room = new URL(link.href);
    room.searchParams.set('embed', '1');
    walkthrough.src = room.href;
    walkthrough.focus();
  });
}
