# Security

Report a vulnerability privately, with **Report a vulnerability** in this
repository's Security tab, not in a public issue. Only the latest release is
fixed.

Known and intended, so not a vulnerability by itself:

- without `ENGINE_TOKEN` the server answers anyone who can reach its port;
- whoever holds the token can have the engine open any file its user can read,
  and post a job's summary to an address of their choosing.

Keep it on a private network, with a token, as a user that can read only the
media.
