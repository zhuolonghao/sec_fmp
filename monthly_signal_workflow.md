# Monthly Stock Signal Review Workflow

This workflow describes how a monthly stock signal is validated, reviewed, and recorded.

```mermaid
flowchart TD
    A["Monthly signal on a stock (start of month)<br/><i>Where: 02_development / cm_xx.py</i>"] --> B["Validation 1: Data checks<br/>Historical trend by tax ID and line of business<br/>Exposure, utilization rate, BQR and CQR changes<br/><i>Where: Terra data + query</i>"]
    B --> C{Pass?}
    C -->|No| X[Drop signal]
    C -->|Yes| D["Validation 2: BQR grading review<br/>Financial data and judgmental support for the BQR score<br/><i>Where: Terra data + query</i>"]
    D --> E{Pass?}
    E -->|No| X
    E -->|Yes| F["Pillar 1: Backtesting<br/>Inputs: Terra data spreadsheet by tax ID + LOB spreadsheet copy-paste<br/><i>Where: 07_screening_history.py</i>"]
    E -->|Yes| G["Pillar 2: EBITDA-centric framework<br/><i>Where: ChatGPT</i>"]
    F --> H{Decision}
    G --> H
    H --> I["Update ledger spreadsheet with the decision<br/><i>Where: 02_development</i>"]
    H --> J["Record EBITDA numbers<br/><i>Where: OneNote app</i>"]
```
