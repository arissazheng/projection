for (const group of document.querySelectorAll('.switch')) {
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

const cover = document.getElementById('walkthrough-cover');
const frame = document.getElementById('walkthrough-frame');
for (const link of document.querySelectorAll('[data-walkthrough]')) {
  link.addEventListener('click', (event) => {
    if (event.ctrlKey || event.metaKey || event.altKey || event.shiftKey) return;
    event.preventDefault();
    if (frame.src !== link.href) frame.src = link.href;
    frame.title = `${link.dataset.walkthrough} walkthrough`;
    frame.hidden = false;
    cover.hidden = true;
    frame.focus();
  });
}
