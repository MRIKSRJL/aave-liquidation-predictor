"""GraphQL queries for Messari Aave V3 account and liquidation extraction."""

from __future__ import annotations

POSITION_FIELDS = """
        id
        side
        balance
        isCollateral
        hashClosed
        blockNumberClosed
        asset {
          symbol
          decimals
          lastPriceUSD
        }
        market {
          liquidationThreshold
          maximumLTV
          canUseAsCollateral
          inputTokenPriceUSD
          inputToken {
            symbol
            decimals
            lastPriceUSD
          }
        }
"""

ACCOUNT_FIELDS = f"""
        id
        liquidationCount
        openPositionCount
        positions(
          first: $positionFirst
          orderBy: id
          orderDirection: asc
          where: {{ balance_gt: "0" }}
        ) {{
{POSITION_FIELDS}
        }}
"""

HEALTHY_ACCOUNTS_QUERY = f"""
query HealthyAccounts(
  $lastId: ID!
  $pageSize: Int!
  $positionFirst: Int!
  $block: Int
) {{
  _meta(block: {{ number: $block }}) {{
    block {{
      number
      timestamp
      hash
    }}
  }}
  accounts(
    first: $pageSize
    orderBy: id
    orderDirection: asc
    where: {{ id_gt: $lastId }}
    block: {{ number: $block }}
  ) {{
{ACCOUNT_FIELDS}
  }}
}}
"""

HEALTHY_ACCOUNTS_LATEST_QUERY = f"""
query HealthyAccountsLatest(
  $lastId: ID!
  $pageSize: Int!
  $positionFirst: Int!
) {{
  _meta {{
    block {{
      number
      timestamp
      hash
    }}
  }}
  accounts(
    first: $pageSize
    orderBy: id
    orderDirection: asc
    where: {{ id_gt: $lastId }}
  ) {{
{ACCOUNT_FIELDS}
  }}
}}
"""

ACCOUNT_POSITIONS_PAGE_QUERY = f"""
query AccountPositionsPage(
  $accountId: String!
  $lastId: ID!
  $positionFirst: Int!
  $block: Int
) {{
  positions(
    first: $positionFirst
    orderBy: id
    orderDirection: asc
    where: {{
      account: $accountId
      balance_gt: "0"
      id_gt: $lastId
    }}
    block: {{ number: $block }}
  ) {{
{POSITION_FIELDS}
  }}
}}
"""

ACCOUNT_POSITIONS_PAGE_LATEST_QUERY = f"""
query AccountPositionsPageLatest(
  $accountId: String!
  $lastId: ID!
  $positionFirst: Int!
) {{
  positions(
    first: $positionFirst
    orderBy: id
    orderDirection: asc
    where: {{
      account: $accountId
      balance_gt: "0"
      id_gt: $lastId
    }}
  ) {{
{POSITION_FIELDS}
  }}
}}
"""

LIQUIDATION_EVENTS_QUERY = """
query LiquidationEvents($lastId: ID!, $pageSize: Int!) {
  liquidates(
    first: $pageSize
    orderBy: id
    orderDirection: asc
    where: { id_gt: $lastId }
  ) {
    id
    hash
    timestamp
    blockNumber
    liquidatee {
      id
    }
  }
}
"""

ACCOUNTS_AT_BLOCK_QUERY = f"""
query AccountsAtBlock(
  $ids: [ID!]!
  $pageSize: Int!
  $positionFirst: Int!
  $block: Int!
) {{
  accounts(
    first: $pageSize
    where: {{ id_in: $ids }}
    block: {{ number: $block }}
  ) {{
{ACCOUNT_FIELDS}
  }}
  _meta(block: {{ number: $block }}) {{
    block {{
      number
      timestamp
      hash
    }}
  }}
}}
"""
