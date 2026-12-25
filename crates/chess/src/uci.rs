//! Universal Chess Interface (UCI) protocol server loop.

use std::io::{self, BufRead, Write};
use std::time::Duration;

use crate::board::Board;
use crate::search::{SearchConfig, Searcher, MATE_SCORE, MATE_THRESHOLD};
use crate::types::Color;

pub const ENGINE_NAME: &str = "ClassicalChess";
pub const ENGINE_AUTHOR: &str = "classical-game-agents";

/// Run the interactive UCI protocol loop over the provided reader and writer.
pub fn run_uci_loop<R: BufRead, W: Write>(reader: R, mut writer: W) -> io::Result<()> {
    let mut board = Board::startpos();
    let mut history = vec![board.hash()];
    let mut searcher = Searcher::new(SearchConfig::default());

    for line in reader.lines() {
        let line = line?;
        let trimmed = line.trim();
        if trimmed.is_empty() {
            continue;
        }
        let tokens: Vec<&str> = trimmed.split_whitespace().collect();
        match tokens[0] {
            "uci" => {
                writeln!(writer, "id name {ENGINE_NAME}")?;
                writeln!(writer, "id author {ENGINE_AUTHOR}")?;
                writeln!(
                    writer,
                    "option name Hash type spin default 16 min 1 max 512"
                )?;
                writeln!(writer, "uciok")?;
                writer.flush()?;
            }
            "isready" => {
                writeln!(writer, "readyok")?;
                writer.flush()?;
            }
            "setoption" => {
                handle_setoption(&tokens, &mut searcher);
            }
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
                        let plies = MATE_SCORE - score.abs();
                        let moves = (plies + 1) / 2;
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
                writeln!(writer, "{board}\nFEN: {}", board.to_fen())?;
                writer.flush()?;
            }
            "stop" => {}
            "quit" => break,
            _ => {}
        }
    }
    Ok(())
}

fn handle_setoption(tokens: &[&str], searcher: &mut Searcher) {
    let mut name = None;
    let mut value = None;
    let mut i = 1;
    while i < tokens.len() {
        if tokens[i] == "name" && i + 1 < tokens.len() {
            name = Some(tokens[i + 1]);
            i += 2;
        } else if tokens[i] == "value" && i + 1 < tokens.len() {
            value = Some(tokens[i + 1]);
            i += 2;
        } else {
            i += 1;
        }
    }
    if let (Some(n), Some(v)) = (name, value) {
        if n.eq_ignore_ascii_case("hash") {
            if let Ok(mb) = v.parse::<usize>() {
                searcher.resize_tt(mb.clamp(1, 512));
            }
        }
    }
}

fn parse_position(tokens: &[&str]) -> Result<(Board, Vec<u64>), String> {
    if tokens.len() < 2 {
        return Err("missing position arguments".into());
    }
    let (mut board, mut idx) = if tokens[1] == "startpos" {
        (Board::startpos(), 2)
    } else if tokens[1] == "fen" {
        let mut fen_parts = Vec::new();
        let mut i = 2;
        while i < tokens.len() && tokens[i] != "moves" {
            fen_parts.push(tokens[i]);
            i += 1;
        }
        (Board::from_fen(&fen_parts.join(" "))?, i)
    } else {
        return Err(format!("unsupported position kind '{}'", tokens[1]));
    };

    let mut history = vec![board.hash()];
    if idx < tokens.len() && tokens[idx] == "moves" {
        idx += 1;
        while idx < tokens.len() {
            let mv = board.parse_uci_move(tokens[idx])?;
            board = board.make_move(mv);
            history.push(board.hash());
            idx += 1;
        }
    }
    Ok((board, history))
}

fn parse_go(tokens: &[&str], side: Color) -> (u8, Option<Duration>) {
    let mut depth: Option<u8> = None;
    let mut movetime: Option<u64> = None;
    let mut wtime: Option<u64> = None;
    let mut btime: Option<u64> = None;
    let mut winc: u64 = 0;
    let mut binc: u64 = 0;
    let mut movestogo: u64 = 30;

    let mut i = 1;
    while i < tokens.len() {
        match tokens[i] {
            "depth" if i + 1 < tokens.len() => {
                depth = tokens[i + 1].parse().ok();
                i += 2;
            }
            "movetime" if i + 1 < tokens.len() => {
                movetime = tokens[i + 1].parse().ok();
                i += 2;
            }
            "wtime" if i + 1 < tokens.len() => {
                wtime = tokens[i + 1].parse().ok();
                i += 2;
            }
            "btime" if i + 1 < tokens.len() => {
                btime = tokens[i + 1].parse().ok();
                i += 2;
            }
            "winc" if i + 1 < tokens.len() => {
                winc = tokens[i + 1].parse().unwrap_or(0);
                i += 2;
            }
            "binc" if i + 1 < tokens.len() => {
                binc = tokens[i + 1].parse().unwrap_or(0);
                i += 2;
            }
            "movestogo" if i + 1 < tokens.len() => {
                movestogo = tokens[i + 1].parse().unwrap_or(30).max(1);
                i += 2;
            }
            _ => i += 1,
        }
    }

    if let Some(ms) = movetime {
        return (depth.unwrap_or(63), Some(Duration::from_millis(ms.max(1))));
    }

    let (our_time, our_inc) = match side {
        Color::White => (wtime, winc),
        Color::Black => (btime, binc),
    };
    if let Some(remaining) = our_time {
        let budget = (remaining / movestogo + (our_inc * 3) / 4)
            .min(remaining / 2)
            .max(10);
        return (depth.unwrap_or(63), Some(Duration::from_millis(budget)));
    }

    (depth.unwrap_or(6), None)
}
