//! Original four-shade title art, baked into the cartridge at compile time.
//! The startup tile map temporarily owns VRAM before the keyboard font loads.

const WIDTH: usize = 160;
type Sky = [[u8; WIDTH]; 144];

/// A quiet star field behind an obliquely lit, banded planet. Integer pixel
/// tests keep the generated cartridge identical across build hosts.
fn sky() -> Sky {
    let mut sky = [[0; WIDTH]; 144];
    for (x, y) in [(17, 17), (131, 56), (106, 8), (28, 66)] {
        for d in 0..=3 {
            for p in [y - d, y + d] {
                sky[p][x] = 3 - d as u8 / 2;
            }
            for p in [x - d, x + d] {
                sky[y][p] = 3 - d as u8 / 2;
            }
        }
    }
    for i in 1..50 {
        sky[(i * 43 + i * i) % 76 + 2][(i * 83) % 154 + 3] = 1 + (i % 3) as u8;
    }
    for (row, line) in sky.iter_mut().enumerate().take(81) {
        for (col, pixel) in line.iter_mut().enumerate() {
            let x = col as i32 - 80;
            let y = row as i32 - 41;
            let r = x * x + y * y;
            let tilt = y + x * 3 / 8;
            let ring = x * x + 32 * tilt * tilt;
            if r <= 33 * 33 {
                let light = (x + 13).pow(2) + (y + 8).pow(2);
                let band = (tilt + 52 + x * x / 180) % 19;
                *pixel = match () {
                    _ if r >= 32 * 32 && x + y < 10 => 3,
                    _ if r >= 32 * 32 => 1,
                    _ if light > 37 * 37 => 0,
                    _ if light > 34 * 34 && (x + y) & 1 == 0 => 0,
                    _ if light > 30 * 30 || matches!(band, 0 | 1 | 6) => 1,
                    _ if light < 19 * 19 && !matches!(band, 4..=8) => 3,
                    _ if band == 3 || band == 12 => 3,
                    _ => 2,
                };
            }
            // The far arc goes behind the planet. The near arc casts a
            // narrow shadow across it, with a fine detached outer ring.
            if tilt > 0 || r > 35 * 35 {
                *pixel = match ring {
                    1400..=1549 => 1,
                    1550..=2500 => 3,
                    2501..=3000 => 2,
                    3001..=3750 => 0,
                    3751..=4096 => 2,
                    _ => *pixel,
                };
            }
        }
    }
    sky
}

// Five-bit rows. The two lines have different tracking and stroke widths.
fn lettering(sky: &mut Sky) {
    const O: [u8; 7] = [14, 17, 17, 17, 17, 17, 14];
    const C: [u8; 7] = [15, 16, 16, 16, 16, 16, 15];
    const E: [u8; 7] = [31, 16, 16, 30, 16, 16, 31];
    let pocket = [
        [30, 17, 17, 30, 16, 16, 16],
        O,
        C,
        [17, 18, 20, 24, 20, 18, 17],
        E,
        [31, 4, 4, 4, 4, 4, 4],
    ];
    let oracle = [
        O,
        [30, 17, 17, 30, 20, 18, 17],
        [14, 17, 17, 31, 17, 17, 17],
        C,
        [16, 16, 16, 16, 16, 16, 31],
        E,
    ];
    for (letters, left, top, pitch, w, h, shade) in [
        (pocket, 25, 82, 20, 2, 2, 2),
        (oracle, 10, 101, 24, 4, 3, 3),
    ] {
        for (i, letter) in letters.iter().enumerate() {
            for (r, bits) in letter.iter().enumerate() {
                for c in 0..5 {
                    if bits & (16 >> c) != 0 {
                        let x = left + pitch * i + w * c;
                        let y = top + r * h;
                        for line in &mut sky[y..y + h] {
                            line[x..x + w].fill(shade);
                        }
                    }
                }
            }
        }
    }
}

pub(super) fn title() -> (Vec<u8>, Vec<u8>) {
    let mut sky = sky();
    lettering(&mut sky);
    // Tiles 0 and 1 form a 16-segment launch indicator.
    let mut track = [0; 16];
    track[6] = 0x7e;
    track[8] = 0x7e;
    let mut lit = track;
    lit[7] = 0x7e;
    lit[9] = 0x7e;
    let mut tiles = vec![track, lit];
    let mut map = vec![0; 32 * 18];
    for ty in 0..18 {
        for tx in 0..20 {
            let mut tile = [0u8; 16];
            for y in 0..8 {
                for x in 0..8 {
                    let p = sky[8 * ty + y][8 * tx + x];
                    tile[2 * y] |= (p & 1) << (7 - x);
                    tile[2 * y + 1] |= (p >> 1) << (7 - x);
                }
            }
            let id = tiles.iter().position(|t| *t == tile).unwrap_or_else(|| {
                tiles.push(tile);
                tiles.len() - 1
            });
            map[ty * 32 + tx] = u8::try_from(id).expect("title must fit the DMG tile set");
        }
    }
    map[16 * 32 + 2..16 * 32 + 18].fill(0);
    (tiles.into_iter().flatten().collect(), map)
}

// A one-tile-high skyline along the bottom edge of the console.
pub(super) const RIDGE: [u8; 128] = [
    1, 1, 2, 2, 3, 4, 5, 5, 4, 4, 3, 4, 5, 6, 7, 8, 7, 6, 6, 5, 4, 4, 3, 3, 2, 3, 2, 2, 2, 1, 1, 2,
    2, 3, 3, 4, 5, 4, 3, 3, 2, 2, 2, 2, 1, 1, 1, 1, 2, 2, 1, 1, 1, 2, 2, 3, 3, 3, 2, 2, 2, 2, 2, 1,
    1, 1, 1, 1, 1, 2, 2, 2, 2, 3, 4, 3, 3, 2, 2, 2, 2, 1, 1, 2, 2, 2, 3, 3, 4, 5, 5, 4, 4, 3, 2, 1,
    2, 3, 3, 4, 5, 6, 7, 6, 5, 5, 5, 4, 3, 3, 4, 5, 6, 7, 6, 5, 5, 4, 3, 4, 3, 3, 2, 2, 2, 1, 1, 1,
];
