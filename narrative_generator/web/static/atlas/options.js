const provider = document.getElementById('id_provider');
const local = document.querySelector('[data-connection="local"]');
const openai = document.querySelector('[data-connection="openai"]');
let lastLocal = provider.value === 'ollama' ? 'ollama' : 'openai_compatible';

function updateConnection() {
  const selected = provider.value;
  openai.hidden = selected !== 'openai';
  local.hidden = selected === 'openai';
  if (selected === 'openai' || selected === lastLocal) return;

  for (const input of local.querySelectorAll('[data-ollama]')) {
    if (!input.value || input.value === input.dataset[lastLocal === 'ollama' ? 'ollama' : 'compatible']) {
      input.value = input.dataset[selected === 'ollama' ? 'ollama' : 'compatible'];
    }
  }
  lastLocal = selected;
}

updateConnection();
provider.addEventListener('change', updateConnection);
