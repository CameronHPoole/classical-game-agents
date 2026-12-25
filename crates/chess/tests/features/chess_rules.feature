Feature: Chess Rules and Terminal Conditions
  As a classical game-playing engine
  I must enforce standard chess rules accurately
  So that both search and simulation arena outcomes are sound.

  Scenario: Kingside castling moves both king and rook and removes castling rights
    Given the position "r3k2r/8/8/8/8/8/8/R3K2R w KQkq - 0 1"
    When the move "e1g1" is played
    Then square "g1" contains a white "king"
    And square "f1" contains a white "rook"
    And castling rights are "kq"

  Scenario: Castling through an attacked square is illegal
    Given the position "4k2r/8/8/8/8/5r2/8/R3K2R w KQ - 0 1"
    Then the move "e1g1" is illegal
    And the move "e1c1" is legal

  Scenario: En passant capture removes the passed pawn
    Given the position "4k3/8/8/3pP3/8/8/8/4K3 w - d6 0 1"
    When the move "e5d6" is played
    Then square "d6" contains a white "pawn"
    And square "d5" is empty

  Scenario: En passant capture exposing own king along a rank is illegal
    Given the position "8/8/8/K2pP2r/8/8/8/7k w - d6 0 1"
    Then the move "e5d6" is illegal

  Scenario: Pawn promotion replaces the pawn with the promoted piece
    Given the position "7k/4P3/8/8/8/8/8/4K3 w - - 0 1"
    When the move "e7e8q" is played
    Then square "e8" contains a white "queen"

  Scenario: Stalemate is detected as a draw
    Given the position "7k/5Q2/6K1/8/8/8/8/8 b - - 0 1"
    Then the game outcome is draw "stalemate"

  Scenario: Checkmate is detected as a win for the attacker
    Given the position "6k1/5ppp/8/8/8/8/5PPP/3R2K1 w - - 0 1"
    When the move "d1d8" is played
    Then the game outcome is a win for "white"

  Scenario: Fifty-move rule triggers a draw at 100 halfmoves
    Given the position "4k3/8/8/8/8/8/8/4K2R w - - 100 60"
    Then the game outcome is draw "50-move rule"

  Scenario: Threefold repetition triggers a draw in the simulation game
    Given the starting position
    When the moves "g1f3 g8f6 f3g1 f6g8 g1f3 g8f6 f3g1 f6g8" are played
    Then the game outcome is draw "threefold repetition"
