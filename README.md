# wilsonck75.github.io

Personal Jekyll site for [Charlie Wilson](https://wilsonck75.github.io).

## Stack

- Jekyll 4.4.x
- Ruby 3.2.x
- Local layouts and styles

## Public routes

- `/` Home
- `/work/` Case studies
- `/work/<slug>/` One case study
- `/about/`
- `/resume/` HTML resume and PDF
- `/writing/` Short notes
- `/earlier/` Older projects

## Local development

1. Install Ruby `3.2.x`.
2. Install the Bundler version locked by the repo: `gem install bundler:4.0.4`
3. `bundle install`
4. `bundle exec jekyll serve --livereload`
5. `bundle exec jekyll build`

The generated site is written to `_site/`, which is gitignored.

## Publication notes

Paladin case studies use synthetic examples only. The resume PDF is `docs/CharlieWilson_CV.pdf`.
