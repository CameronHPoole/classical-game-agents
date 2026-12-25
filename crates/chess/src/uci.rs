//! Universal Chess Interface (UCI) protocol server loop.

use std::io::{self, BufRead, Write};
use std::time::Duration;

use crate::board::Board;
use crate::search::{SearchConfig, Searcher, MATE_SCORE, MATE_THRESHOLD};
use crate::types::Color;

pub fn run_uci_loop<R: BufRead, W: Write>(reader: R, mut writer: W) -> io::Result<()> {
    let mut board = Board::startpos();
    let mut history = vec![board.hash()];
    let mut searcher = Searcher::new(SearchConfig::default());

    for line in reader.lines() {
        let line = line?;
        let tokens: Vec<&str> = line.split_whitespace().collect();
        let Some(&cmd) = tokens.first() else { continue };
        match cmd {
            "uci" => {
                writeln!(
                    writer,
                    "id name ClassicalChess\nid author classical-game-agents\noption name Hash type spin default 16 min 1 max 512\nuciok"
                )?;
                writer.flush()?;
            }
            "isready" => {
                writeln!(writer, "readyok")?;
                writer.flush()?;
            }
            "setoption" => handle_setoption(&tokens, &mut searcher),
            "ucinewgame" => {
                searcher.clear();
                board = Board::startpos();
                history = vec![board.hash()];
            }
            "position" => {
                if let Ok((b, h)) = parse_position(&tokens) {
                    board = b;
                    history = h;
                }
            }
            "go" => {
                let (depth, movetime) = parse_go(&tokens, board.side_to_move());
                searcher.config_mut().max_depth = depth;
                searcher.config_mut().time_limit = movetime;
                let res = searcher.search(&board, &history, |d, score, pv, stats| {
                    let score_str = if score.abs() >= MATE_THRESHOLD {
                        let moves = (MATE_SCORE - score.abs() + 1) / 2;
                        if score > 0 {
                            format!("mate {moves}")
                        } else {
                            format!("mate -{moves}")
                        }
                    } else {
                        format!("cp {score}")
                    };
                    let pv_str: Vec<String> = pv.iter().map(|m| m.to_uci()).collect();
                    let _ = writeln!(
                        writer,
                        "info depth {d} score {score_str} nodes {} nps {} time {} pv {}",
                        stats.total_nodes(),
                        stats.nps(),
                        stats.elapsed.as_millis(),
                        pv_str.join(" ")
                    );
                    let _ = writer.flush();
                });
                writeln!(writer, "bestmove {}", res.best_move.to_uci())?;
                writer.flush()?;
            }
            "d" => {
                writeln!(writer, "{board}FEN: {}", board.to_fen())?;
                writer.flush()?;
            }
            "quit" => break,
            _ => {}
        }
    }
    Ok(())
}

fn handle_setoption(tokens: &[&str], searcher: &mut Searcher) {
    let name = tokens.windows(2).find(|w| w[0] == "name").map(|w| w[1]);
    let value = tokens.windows(2).find(|w| w[0] == "value").map(|w| w[1]);
    if let (Some(n), Some(v)) = (name, value) {
        if n.eq_ignore_ascii_case("hash") {
            if let Ok(mb) = v.parse::<usize>() {
                searcher.resize_tt(mb.clamp(1, 512));
            }
        }
    }
}

fn parse_position(tokens: &[&str]) -> Result<(Board, Vec<u64>), String> {
    let (mut board, mut idx) = match tokens.get(1).copied() {
        Some("startpos") => (Board::startpos(), 2),
        Some("fen") => {
            let mut i = 2;
            while i < tokens.len() && tokens[i] != "moves" {
                i += 1;
            }
            (Board::from_fen(&tokens[2..i].join(" "))?, i)
        }
        _ => return Err("invalid position command".into()),
    };
    let mut history = vec![board.hash()];
    if tokens.get(idx) == Some(&"moves") {
        idx += 1;
        for &uci in &tokens[idx..] {
            board = board.make_move(board.parse_uci_move(uci)?);
            history.push(board.hash());
        }
    }
    Ok((board, history))
}

fn parse_go(tokens: &[&str], side: Color) -> (u8, Option<Duration>) {
    let get = |k: &str| {
        tokens
            .windows(2)
            .find(|w| w[0] == k)
            .and_then(|w| w[1].parse::<u64>().ok())
    };
    let depth = get("depth").map(|d| d as u8);
    if let Some(ms) = get("movetime") {
        return (depth.unwrap_or(63), Some(Duration::from_millis(ms.max(1))));
    }
    let (rem, inc) = if side == Color::White {
        (get("wtime"), get("winc").unwrap_or(0))
    } else {
        (get("btime"), get("binc").unwrap_or(0))
    };
    if let Some(remaining) = rem {
        let mtg = get("movestogo").unwrap_or(30).max(1);
        let budget = (remaining / mtg + (inc * 3) / 4).min(remaining / 2).max(10);
        return (depth.unwrap_or(63), Some(Duration::from_millis(budget)));
    }
    (depth.unwrap_or(6), None)
}
