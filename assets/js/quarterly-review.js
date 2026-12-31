// Without JavaScript both worked examples remain readable, with their headings.
const controls = document.querySelector('.sample .switch');
const metrics = controls.querySelectorAll('button');

function selectMetric(selected) {
  for (const button of metrics) {
    const panel = document.getElementById(button.getAttribute('aria-controls'));
    button.setAttribute('aria-pressed', String(button === selected));
    panel.hidden = button !== selected;
  }
}

for (const button of metrics) {
  button.addEventListener('click', () => selectMetric(button));
}
selectMetric(metrics[0]);
controls.hidden = false;
