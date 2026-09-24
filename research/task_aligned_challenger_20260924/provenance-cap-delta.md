# Prospective named-role provenance cap correction

Status: source implementation only; no qualification or fixture execution.
The previous preparation report is unchanged. Root supplied the named CZ report
size of 5,621,722 bytes; this delta does not reopen that metadata or a checkpoint.

The strict v3 metadata callback now binds each path and byte hash to one declared
role, consumes each role at most once, and applies these pre-read limits:

| Role | Physical read ceiling |
| --- | ---: |
| `cz_report` | 8 MiB |
| `completed_evaluation` | 1 MiB |
| `preview` | 1 MiB |
| `training_intent` | 1 MiB |

The complete four-record validation is bounded by 11 MiB. The standard public
freeze/build/validate chain performs three such validations, bounded by 33 MiB
and twelve metadata opens. Root's named source inventory reports actual aggregate
consumption of 19,017,459 bytes across those three passes; this number is supplied
metadata, not a measurement performed for this delta. The reader rejects oversized
files using fstat before allocation/parsing, reads no more than the role cap,
checks size and identity again, and authenticates the exact bytes it parsed.
V2 and all scientific criteria are unchanged.

Three additional prospective reader cases use a mocked file identity and an
in-memory stream. The accepted case supplies exactly 5,621,722 bytes of valid JSON;
the two rejected cases advertise 8 MiB + 1 and 1 MiB + 1 and must stop before read.
They create zero filesystem artifacts, perform three synthetic opens/fstat paths,
and only one bounded payload read/JSON parse. That accepted case performs two
SHA-256 operations (reader and expected-value assertion). Allow 32 MiB transient
memory for the fixture's payload construction, stream and parsing copies. Existing
callback tests additionally assert all four role caps; semantic tests assert the
11 MiB summary. No extra validator calls are introduced by these assertions.
The integration suite now contains seventeen prospective cases. The existing
complete API case retains its eleven JSON files <= 1 MiB, thirty-two JSON opens,
and twelve provenance-source reads. None of these cases was executed.

Verification was limited to source formatting and built-in compilation of the
four changed Python files, without importing their modules. No gameplay, models,
checkpoints, historical metadata, fixture construction, or old audits were run.
