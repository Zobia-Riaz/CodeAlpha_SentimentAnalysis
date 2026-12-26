# Sentiment insights

13,098 texts analysed.

## Public opinion by source (%)

| source | Positive | Neutral | Negative |
|---|---|---|---|
| Amazon reviews | 50.9 | 29.5 | 19.6 |
| News | 35.8 | 35.8 | 28.4 |
| Social media | 65.4 | 6.0 | 28.6 |

Texts with no emotion keyword: 82%.

## Product aspects in Amazon text

| aspect | mentions | positive_% | negative_% |
|---|---|---|---|
| service/support | 135 | 45.2 | 33.3 |
| software | 221 | 53.8 | 21.3 |
| build quality | 189 | 68.3 | 20.1 |
| ease of use | 176 | 73.3 | 19.3 |
| picture/screen | 335 | 63.3 | 18.2 |
| sound | 169 | 72.8 | 16.6 |
| price/value | 231 | 64.1 | 16.0 |
| battery | 152 | 53.3 | 15.8 |

**Product development:** review complaints about *service/support* first (33% of its mentions are negative).

**Marketing:** *ease of use* has the highest positive share (73%); check those comments for messages worth using.

## How reliable is this?

Accuracy against human ratings: **65.5%**, macro F1: **0.63**.

| source | texts | accuracy_% | correlation |
|---|---|---|---|
| Amazon reviews | 3708.0 | 59.87 | 0.59 |
| News | 5190.0 | 55.8 | 0.5 |
| Social media | 4200.0 | 82.36 | 0.87 |

Human neutral means a mean rating between -0.5 and +0.5. VADER's authors developed and tested it on these datasets, so expect lower accuracy on new data.

## Limits

These are old research samples without dates, so they show patterns across sources, not current opinion or trends over time. Aspect and emotion matching use keywords and miss context.