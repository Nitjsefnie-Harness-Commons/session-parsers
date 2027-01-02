# Contributing

## Claim the issue

Comment exactly `/claim` on the issue, and the bot assigns it to you. A pull
request passes `pr gate` only when its issue is assigned to its author.
`/unclaim` gives the issue back, and a claim ends after 7 days without
activity. You can hold two claims at a time.

## Propose the change

Open a pull request and fill in `.github/PULL_REQUEST_TEMPLATE.md` under its
own headings. Name the issue under "Related Issues and Pull Requests", as
`Fixes #N` with its number.

`pr gate` checks the description, the assigned issue and the commits. It skips
a draft and runs when you mark it ready. Every later edit and push runs it
again, so a fault is mended in the same pull request. A claim alone does not run
it: edit the description after you claim.

Commit with an email address that belongs to your GitHub account. The gate
refuses a commit whose author it cannot tell.

## Commit messages

Every commit message follows [Conventional Commits](https://www.conventionalcommits.org/):
`type(scope)!: subject`. The scope and the `!` are optional. The type is one of
`build`, `chore`, `ci`, `docs`, `feat`, `fix`, `perf`, `refactor`, `revert`,
`style` or `test`. A breaking change carries the `!`, and the type has to match
the change.

## File sizes

`.github/size-baseline.json` records the line count of each large file and of
`tests/` as a whole, and `size baseline` fails when one grows. Put new code in a
small module of its own, or shorten the file by as many lines as you add. Do not
raise a record by hand.

A new file needs its own `!/path` line in `.gitignore`, or git does not see it.

## Development

The test, lint and audit commands are in the README's
[Development](README.md#development) section.
