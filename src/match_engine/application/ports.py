"""Ports: interfaces the application layer needs from the outside world.

Concrete implementations live in ``match_engine.adapters`` and are chosen in
``match_engine.composition``. Protocols are added here as their phases land:

- Phase 1: ``RawDataSource``, ``MatchRepository``
- Phase 2: ``RatingsRepository``
- Phase 3: ``ModelStore``, ``ModelTrainer``
- Phase 4: ``NewsProvider``, ``ContextScorer``
- Phase 5: ``FixtureSource``
- All:    ``Clock``
"""
