# Bookstore dynamic detection — activity-floor fix

`smells_dynamic.csv` is the union of two runs:

1. The originally committed prediction run, which used real Spring config
   scanning (`--spring-config-root`) to detect Shared Persistency from
   `application.yml` DB settings.
2. A rerun with a corrected activity floor: the default floor excludes any
   service below the 20th percentile of call volume from every smell check.
   On Bookstore's 6 traced services, that structurally excludes one service
   regardless of how active it actually is — `bookstore-account` (745 calls,
   the lowest of six, but not negligible) was being excluded from every
   smell check as a result, including Service Intimacy, where its
   intimacy-ratio feature (1.000 — the maximum possible value) is the
   strongest signal in the dataset. The fix caps the activity floor at a
   small absolute call count (10) instead of a population-relative
   percentile, so it no longer discards a fixed fraction of any system
   regardless of size.

The rerun does not have access to the Spring config scan (no local checkout
of the Bookstore source), so its own Shared Persistency detections are
weaker than the original run's config-based ones. Taking the union keeps
the original run's config-based Shared Persistency detections while adding
whatever new correct detections the activity-floor fix unlocks for the
previously-excluded service.

Net effect on the 45-pair validated ground truth: TP 18→22, FP 6→8,
F1 0.522→0.587.
