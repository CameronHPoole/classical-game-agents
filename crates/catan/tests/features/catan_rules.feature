Feature: Settlers of Catan Core Rules and Victory Conditions
  As a classical game-playing simulator
  I must enforce base Catan rules accurately
  So that Expectiminimax, CognitivePlayer, and ISMCTS agents train and benchmark on a valid rulebook.

  Scenario: Snake-draft setup advances in reverse on round two and grants starting resources
    Given a new 4-player Catan game with seed 42
    When all players place their first setup settlement and road
    Then the acting player is 3
    And the phase is "SetupSettlement(1)"
    When player 3 places their second setup settlement on a non-desert vertex and a road
    Then player 3 has at least 1 resource card

  Scenario: Distance rule forbids building adjacent to an existing settlement
    Given a new 4-player Catan game with seed 42
    When player 0 places a setup settlement on vertex 0
    Then all vertices adjacent to vertex 0 are not buildable

  Scenario: Rolling a 7 forces players with more than 7 cards to discard half
    Given a 4-player game in PreRoll phase
    And player 0 has 9 cards and player 1 has 7 cards
    When dice roll 7 occurs
    Then the phase is "Discard"
    And the acting player is 0
    When player 0 discards
    Then player 0 has 5 cards
    And player 1 has 7 cards
    And the phase is "MoveRobber"

  Scenario: Robber blocks production on its hex and steals one card from an adjacent opponent
    Given a 4-player game in Main phase with player 1 settled on a numbered resource hex
    When the robber is moved onto that hex targeting player 1 who holds 3 cards
    Then player 1 has 2 cards
    And rolling that hex's number yields 0 cards to player 1 from that hex

  Scenario: Longest Road is awarded at 5, transferred at 6, and lost when split by an opponent
    Given a 4-player game in Main phase
    When player 0 owns a continuous 6-road chain around the center hex
    Then player 0 holds Longest Road with length 6
    When player 1 places settlements splitting player 0's loop into two 3-road segments
    Then nobody holds Longest Road

  Scenario: Development cards cannot be played on the turn they are bought
    Given a 4-player game in Main phase
    And player 0 has resources for a development card and the top deck card is Knight
    When player 0 buys a development card
    Then player 0 cannot play Knight this turn

  Scenario: Playing a Knight before rolling returns to PreRoll after moving the robber
    Given a 4-player game in PreRoll phase
    And player 0 holds a playable Knight card
    When player 0 plays Knight and moves the robber
    Then the phase is "PreRoll"
    And player 0 has played 1 knight

  Scenario: Largest Army is awarded at 3 knights and transferred at 4 knights
    Given a 4-player game in Main phase
    When player 0 has played 3 knights
    Then player 0 holds Largest Army
    When player 1 plays a 4th knight
    Then player 1 holds Largest Army

  Scenario: Maritime 2-to-1 and 3-to-1 ports override the default 4-to-1 bank trade rate
    Given a 4-player game in Main phase
    When player 0 owns a settlement on a 2-to-1 Wood port
    Then player 0's maritime trade rate for Wood is 2
    And player 0's maritime trade rate for Ore is 4

  Scenario: Reaching 10 Victory Points including a hidden VP card wins immediately
    Given a 4-player game in Main phase
    And player 0 has 8 public Victory Points and 1 Victory Point dev card
    And player 0 has resources for a development card and the top deck card is VictoryPoint
    When player 0 buys a development card
    Then player 0 is the winner
