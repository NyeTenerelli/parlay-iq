"""
PARLAY ENGINE — Fixed Version
Fixes:
- EV formula correct for both positive and negative American odds
- Probability clamped to [0.01, 0.99] after correlation adjustment
- Kelly Criterion protected against out-of-range probabilities
- Correlation weights noted as tunable, not permanently hardcoded
"""

import numpy as np
from typing import List, Dict


class ParlayEngine:

    # ── CORRELATION WEIGHTS ───────────────────────────────────────────────────
    # FIX: These are starting estimates. Tune by running historical backtests
    # and comparing predicted correlation scores to actual joint hit rates.
    CORRELATION_WEIGHTS = {
        ('total_over',   'home_cover'):   0.35,   # fast game → home team wins big
        ('total_under',  'away_cover'):   0.30,   # slow game → road team keeps it close
        ('player_pts',   'home_cover'):   0.40,   # star pts → team covers
        ('total_over',   'player_pts'):   0.38,   # high scoring game → star gets pts
        ('total_under',  'player_pts'):  -0.25,   # low scoring game → fewer pts
        ('home_cover',   'away_cover'):  -1.00,   # can't both cover — never parlay these
    }

    # ── IMPLIED PROBABILITY ───────────────────────────────────────────────────
    @staticmethod
    def american_to_implied(american_odds: int) -> float:
        """
        FIX: Confirmed correct formula for both positive and negative odds.
        Positive odds (+150): implied = 100 / (150 + 100) = 0.40
        Negative odds (-110): implied = 110 / (110 + 100) = 0.5238
        """
        if american_odds > 0:
            return 100 / (american_odds + 100)
        else:
            return abs(american_odds) / (abs(american_odds) + 100)

    # ── EV CALCULATION ────────────────────────────────────────────────────────
    @staticmethod
    def calculate_ev(your_probability: float, american_odds: int) -> Dict:
        """
        FIX: Clear separation of implied probability vs payout multiplier.
        EV = (P_win × profit_per_unit) - (P_lose × stake_per_unit)
        All normalized to $100 stake.
        """
        # Clamp input probability just in case
        your_probability = max(0.01, min(0.99, your_probability))

        # Payout on a $100 bet
        if american_odds > 0:
            profit_if_win = american_odds          # +150 → win $150
        else:
            profit_if_win = (100 / abs(american_odds)) * 100  # -110 → win $90.91

        implied_prob = ParlayEngine.american_to_implied(american_odds)

        # FIX: EV formula
        ev = (your_probability * profit_if_win) - ((1 - your_probability) * 100)

        edge = your_probability - implied_prob

        return {
            'ev_per_100':          round(ev, 2),
            'edge':                round(edge, 4),
            'your_probability':    round(your_probability, 4),
            'implied_probability': round(implied_prob, 4),
            'is_positive_ev':      ev > 0
        }

    # ── CORRELATION SCORE ─────────────────────────────────────────────────────
    def get_correlation_score(self, leg1_type: str, leg2_type: str) -> float:
        """
        Look up correlation between two bet types.
        Returns value in [-1, 1]. Positive = legs support each other.
        """
        key = (leg1_type, leg2_type)
        reverse_key = (leg2_type, leg1_type)
        return self.CORRELATION_WEIGHTS.get(
            key,
            self.CORRELATION_WEIGHTS.get(reverse_key, 0.0)
        )

    # ── ADJUSTED PARLAY PROBABILITY ───────────────────────────────────────────
    def calculate_parlay_probability(self, legs: List[Dict]) -> Dict:
        """
        Calculate true combined probability accounting for correlations.

        Each leg dict:
            { 'type': 'total_over', 'probability': 0.58, 'odds': -110 }

        FIX: Clamp adjusted probability to [0.01, 0.99] after correlation
        so Kelly Criterion never receives an out-of-range value.
        """
        if not legs:
            return {'combined_probability': 0, 'correlation_bonus': 0}

        # Step 1: baseline independent probability (assumes no correlation)
        baseline_prob = 1.0
        for leg in legs:
            p = max(0.05, min(0.75, leg['probability']))
            baseline_prob *= p

        # Step 2: correlation adjustment
        total_correlation = 0.0
        num_pairs = 0

        for i in range(len(legs)):
            for j in range(i + 1, len(legs)):
                corr = self.get_correlation_score(
                    legs[i]['type'],
                    legs[j]['type']
                )
                total_correlation += corr
                num_pairs += 1

        avg_correlation = total_correlation / num_pairs if num_pairs > 0 else 0.0

        # Adjust probability upward for positive correlation
        # Scale: 0.1 correlation ≈ +2% probability boost
        correlation_bonus = avg_correlation * 0.05
        adjusted_prob = baseline_prob * (1 + correlation_bonus)

        # FIX: Hard clamp — probability must stay in [0.01, 0.99]
        adjusted_prob = max(0.01, min(0.99, adjusted_prob))

        return {
            'baseline_probability':  round(baseline_prob, 4),
            'adjusted_probability':  round(adjusted_prob, 4),
            'correlation_bonus':     round(correlation_bonus, 4),
            'avg_correlation':       round(avg_correlation, 4),
            'num_legs':              len(legs)
        }

    # ── KELLY CRITERION ───────────────────────────────────────────────────────
    @staticmethod
    def kelly_criterion(
        probability: float,
        american_odds: int,
        bankroll: float,
        fraction: float = 0.25   # Quarter Kelly by default
    ) -> Dict:
        """
        FIX: Input probability clamped before any calculation.
        Kelly formula: f = (bp - q) / b
        where b = payout ratio, p = win prob, q = lose prob = 1-p
        """
        # FIX: Clamp probability before Kelly to prevent negative bets
        probability = max(0.01, min(0.99, probability))

        if american_odds > 0:
            b = american_odds / 100
        else:
            b = 100 / abs(american_odds)

        p = probability
        q = 1 - p

        # Full Kelly fraction
        kelly_full = (b * p - q) / b

        # If kelly is negative, no bet
        if kelly_full <= 0:
            return {
                'recommended_bet': 0,
                'kelly_full':      round(kelly_full, 4),
                'kelly_fraction':  fraction,
                'reason':          'Negative Kelly — no edge, skip this bet'
            }

        # Apply fractional Kelly (Quarter Kelly = safer)
        kelly_fractional = kelly_full * fraction
        recommended_bet = round(bankroll * kelly_fractional, 2)

        return {
            'recommended_bet':   recommended_bet,
            'kelly_full':        round(kelly_full, 4),
            'kelly_fractional':  round(kelly_fractional, 4),
            'kelly_fraction':    fraction,
            'bankroll':          bankroll,
            'reason':            'Positive edge — bet recommended'
        }

    # ── BUILD PARLAY ──────────────────────────────────────────────────────────
    def build_parlay(
        self,
        legs: List[Dict],
        bankroll: float = 1000.0
    ) -> Dict:
        """
        Full parlay evaluation pipeline.
        Each leg: { 'type', 'probability', 'odds', 'label' }
        """
        if len(legs) < 2:
            return {'error': 'Need at least 2 legs for a parlay'}
        if len(legs) > 4:
            return {'error': 'Max 4 legs recommended for positive EV'}
        
        # Clamp individual leg probabilities
        for leg in legs:
            leg['probability'] = max(0.02, min(0.98, leg['probability']))

        # Check for mutually exclusive legs
        types = [l['type'] for l in legs]
        if 'home_cover' in types and 'away_cover' in types:
            return {'error': 'Cannot parlay home cover + away cover — mutually exclusive'}

        # Combined probability with correlation
        prob_result = self.calculate_parlay_probability(legs)
        combined_prob = prob_result['adjusted_probability']


        # Combined parlay odds (multiply decimal odds)
        combined_decimal = 1.0
        for leg in legs:
            odds = leg['odds']
            if odds > 0:
                decimal = (odds / 100) + 1
            else:
                decimal = (100 / abs(odds)) + 1
            combined_decimal *= decimal

        # Convert back to American odds
        if combined_decimal >= 2.0:
            combined_american = int((combined_decimal - 1) * 100)
        else:
            combined_american = int(-100 / (combined_decimal - 1))


        # EV of the parlay
        ev_result = self.calculate_ev(combined_prob, combined_american)

        # Kelly sizing
        kelly_result = self.kelly_criterion(combined_prob, combined_american, bankroll)

        # Tier classification
        if combined_american <= 400:
            tier = 'Tier 0 — Core (< +400)'
        elif combined_american <= 600:
            tier = 'Tier 1 — Core (+400 to +600)'
        elif combined_american <= 1100:
            tier = 'Tier 2 — Value (+700 to +1100)'
        else:
            tier = 'Tier 3 — Lottery (+1200+)'
        
        print("Leg probs:", [l['probability'] for l in legs])
        print("Baseline prob:", prob_result['baseline_probability'])
        print("Adjusted prob:", prob_result['adjusted_probability'])
        print("Combined odds:", combined_american)
        print("EV per 100:", ev_result['ev_per_100'])
        print("------")

        return {
            'legs':                 [l['label'] for l in legs],
            'num_legs':             len(legs),
            'tier':                 tier,
            'combined_probability': prob_result['adjusted_probability'],
            'baseline_probability': prob_result['baseline_probability'],
            'correlation_bonus':    prob_result['correlation_bonus'],
            'combined_odds':        f"+{combined_american}",
            'ev_per_100':           ev_result['ev_per_100'],
            'edge':                 ev_result['edge'],
            'is_positive_ev':       ev_result['is_positive_ev'],
            'recommended_bet':      kelly_result['recommended_bet'],
            'kelly_reason':         kelly_result['reason']
        }
