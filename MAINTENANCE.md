# Public and research editions

| Edition | Purpose | Data and deliverables |
| --- | --- | --- |
| Research | Internal EOS development and paper reproduction | Use the broadest appropriate release for each protocol. Preserve primary-source provenance, observation identity, experimental grouping, and reference-data labels. |
| Public | Reproducible EOS fitting and testing from a standalone checkout | Include synthetic fixtures and experimental data with documented redistribution terms. Keep the source, license, transformation and checksum for every distributed dataset. |

Develop and validate scientific changes in the research edition. Port individually reviewed source changes and compatible protocol changes to the public edition. Preserve existing run-bundle semantics and check both the fitting and review entry points after porting. Run the automated checks in this repository before releasing. Translate new public-facing documentation, examples and main report controls into English.

Keep experimental downloads, local archives, result bundles, and private protocols outside this checkout. Import user-held data through CSV or a local releases directory. To add a public dataset, verify its applicable license, document the source and modifications in [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md), and add its path explicitly to the release check.
