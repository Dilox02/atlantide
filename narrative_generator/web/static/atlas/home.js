const storyIndex = new Map(JSON.parse(document.getElementById('story-index').textContent).map((story) => [story.id, story]));
const stars = document.querySelector('.story-stars');
const markers = [...stars.querySelectorAll('.story-star')];
const preview = document.querySelector('.story-preview');

function selectStory(marker) {
  const story = storyIndex.get(marker.dataset.story);
  if (!story) return;
  stars.querySelector('[aria-current]')?.removeAttribute('aria-current');
  marker.setAttribute('aria-current', 'true');
  const genre = preview.querySelector('.preview-genre');
  const synopsis = preview.querySelector('.preview-synopsis');
  genre.textContent = story.genre;
  genre.hidden = !story.genre;
  synopsis.textContent = story.synopsis;
  synopsis.hidden = !story.synopsis;
  preview.querySelector('#preview-title').textContent = story.title;
  preview.querySelector('[data-story-height]').textContent = story.height;
  preview.querySelector('[data-story-endings]').textContent = story.endings;
  preview.querySelector('#selected-story-link').href = story.url;
}

stars.addEventListener('click', (event) => {
  const marker = event.target.closest('.story-star');
  if (!marker || event.button || event.metaKey || event.ctrlKey || event.shiftKey || event.altKey) return;
  event.preventDefault();
  selectStory(marker);
  history.replaceState(null, '', marker.href);
  if (matchMedia('(max-width: 760px)').matches) preview.scrollIntoView({ block: 'nearest' });
});

stars.addEventListener('keydown', (event) => {
  const index = markers.indexOf(event.target);
  if (index < 0) return;
  const firstRow = markers[0].parentElement.offsetTop;
  const columns = markers.filter((marker) => Math.abs(marker.parentElement.offsetTop - firstRow) < 24).length;
  const step = {ArrowLeft: -1, ArrowRight: 1, ArrowUp: -columns, ArrowDown: columns}[event.key];
  if (!step) return;
  event.preventDefault();
  markers[Math.max(0, Math.min(markers.length - 1, index + step))].focus();
});
