//! Calendar time (issue #303, Stage 4): what event time is in civil terms, declared per subject.
//!
//! A subject's `calendar_origin` record says which UTC instant one event time is, and the time
//! zone civil projections are read in. Nothing else maps event time to the calendar: a bare
//! numeric `time` is never taken to be a time of day. The zone rules are the tz database bundled
//! with this build (`jiff`'s), never the machine's, so a projection is the same wherever it runs.
//!
//! Instants are compared as integer nanoseconds and converted to event time by one division, so
//! subtracting two large epoch numbers in floating point never decides a small clinical interval.
//! A local timestamp is an instant only through a declared zone: a reading inside a fall-back fold
//! (it occurs twice) is resolved by the binding's declared `ambiguous` rule, and one inside a
//! spring-forward gap (it never occurs) is refused by name.

use jiff::civil::{Date, DateTime};
use jiff::tz::{AmbiguousOffset, TimeZone};
use jiff::{SignedDuration, Timestamp};
use mantra_types::{MantraError, Result};
use schemars::JsonSchema;
use serde::{Deserialize, Serialize};

/// A UTC instant as RFC 3339 text with an explicit offset (`2024-11-03T00:00:00Z`).
pub fn parse_instant(text: &str) -> Result<Timestamp> {
    text.parse::<Timestamp>().map_err(|error| {
        MantraError::Validation(format!(
            "calendar instant `{text}` is not an RFC 3339 instant with an offset: {error} (issue \
#303)"
        ))
    })
}

/// A time zone of the bundled tz database, by its IANA name (`America/New_York`, `UTC`).
pub fn time_zone(name: &str) -> Result<TimeZone> {
    jiff::tz::db().get(name).map_err(|error| {
        MantraError::Validation(format!(
            "time zone `{name}` is not in the bundled tz database: {error} (issue #303)"
        ))
    })
}

/// How a local reading inside a fall-back fold (one that occurs twice) is resolved.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
#[serde(rename_all = "snake_case")]
pub enum AmbiguousLocalTime {
    /// The first occurrence (the offset before the transition).
    Earlier,
    /// The second occurrence (the offset after it).
    Later,
    /// Refused by name.
    Reject,
}

/// The instant a local reading names in `zone`, with a note when a fold was resolved.
pub fn local_instant(
    reading: DateTime,
    zone: &TimeZone,
    ambiguous: AmbiguousLocalTime,
) -> Result<(Timestamp, Option<String>)> {
    let offset = match zone.to_ambiguous_timestamp(reading).offset() {
        AmbiguousOffset::Unambiguous { offset } => return Ok((at(reading, offset)?, None)),
        AmbiguousOffset::Gap { .. } => {
            return Err(MantraError::Validation(format!(
                "local time {reading} does not exist in {}: it is inside a daylight-saving gap \
(issue #303)",
                zone.iana_name().unwrap_or("the declared zone")
            )))
        }
        AmbiguousOffset::Fold { before, after } => match ambiguous {
            AmbiguousLocalTime::Earlier => before,
            AmbiguousLocalTime::Later => after,
            AmbiguousLocalTime::Reject => {
                return Err(MantraError::Validation(format!(
                    "local time {reading} occurs twice in {} (a daylight-saving fold) and the \
binding declares `ambiguous: reject` (issue #303)",
                    zone.iana_name().unwrap_or("the declared zone")
                )))
            }
        },
    };
    let note = format!(
        "local time {reading} occurs twice in {}; read as its {} occurrence (offset {offset})",
        zone.iana_name().unwrap_or("the declared zone"),
        if ambiguous == AmbiguousLocalTime::Earlier {
            "first"
        } else {
            "second"
        }
    );
    Ok((at(reading, offset)?, Some(note)))
}

fn at(reading: DateTime, offset: jiff::tz::Offset) -> Result<Timestamp> {
    offset
        .to_timestamp(reading)
        .map_err(|error| MantraError::Validation(format!("local time {reading}: {error}")))
}

/// A local reading in a declared `strftime` format (`%Y-%m-%d %H:%M`).
pub fn parse_local(text: &str, format: &str) -> Result<DateTime> {
    DateTime::strptime(format, text.trim()).map_err(|error| {
        MantraError::Validation(format!(
            "`{text}` is not a local time in format `{format}`: {error} (issue #303)"
        ))
    })
}

/// `later - earlier` in seconds, from integer nanoseconds.
pub fn seconds_between(earlier: Timestamp, later: Timestamp) -> f64 {
    let nanoseconds = later.as_nanosecond() - earlier.as_nanosecond();
    // Exact to the nanosecond for any interval under about 104 days, and to a relative 2^-53
    // beyond: one rounding, of the difference itself.
    nanoseconds as f64 / 1e9
}

/// What a calendar projection reads.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Projection {
    /// Elapsed civil time since local midnight, in event time units.
    TimeOfDay,
    /// ISO weekday, Monday 1 to Sunday 7.
    DayOfWeek,
    /// 1 to 366.
    DayOfYear,
    /// The civil date as days since 1970-01-01.
    DateOrdinal,
}

/// One subject's calendar: event time `origin_time` is `origin`, read in `zone`, with
/// `seconds_per_unit` seconds per event time unit.
#[derive(Debug, Clone)]
pub struct Calendar {
    pub origin_time: f64,
    pub origin: Timestamp,
    pub zone: TimeZone,
    pub seconds_per_unit: f64,
}

impl Calendar {
    /// The instant of event time `time`.
    pub fn instant(&self, time: f64) -> Timestamp {
        let elapsed =
            SignedDuration::from_secs_f64((time - self.origin_time) * self.seconds_per_unit);
        self.origin.saturating_add(elapsed).unwrap_or(self.origin)
    }

    /// The event time of `instant`.
    pub fn event_time(&self, instant: Timestamp) -> f64 {
        self.origin_time + seconds_between(self.origin, instant) / self.seconds_per_unit
    }

    /// `projection` at event time `time`.
    pub fn project(&self, time: f64, projection: Projection) -> f64 {
        let zoned = self.instant(time).to_zoned(self.zone.clone());
        match projection {
            Projection::TimeOfDay => {
                let clock = zoned.time();
                let seconds = f64::from(clock.hour()) * 3600.0
                    + f64::from(clock.minute()) * 60.0
                    + f64::from(clock.second())
                    + f64::from(clock.subsec_nanosecond()) / 1e9;
                seconds / self.seconds_per_unit
            }
            Projection::DayOfWeek => f64::from(zoned.weekday().to_monday_one_offset()),
            Projection::DayOfYear => f64::from(zoned.day_of_year()),
            Projection::DateOrdinal => days_since_epoch(zoned.date()) as f64,
        }
    }

    /// The event times inside `(start, end)` where `projection` changes other than continuously:
    /// every local midnight, and for the time of day also every offset transition of the zone.
    pub fn changes(
        &self,
        start: f64,
        end: f64,
        projection: Projection,
        cap: usize,
    ) -> Result<Vec<f64>> {
        let (from, to) = (self.instant(start), self.instant(end));
        let mut out = Vec::new();
        let mut day = from.to_zoned(self.zone.clone()).date();
        loop {
            day = day
                .tomorrow()
                .map_err(|error| MantraError::Validation(error.to_string()))?;
            let midnight = day
                .to_zoned(self.zone.clone())
                .map_err(|error| MantraError::Validation(error.to_string()))?
                .timestamp();
            if midnight >= to {
                break;
            }
            out.push(self.event_time(midnight));
            if out.len() > cap {
                return Err(too_many(cap));
            }
        }
        if projection == Projection::TimeOfDay {
            for transition in self.zone.following(from) {
                let instant = transition.timestamp();
                if instant >= to {
                    break;
                }
                out.push(self.event_time(instant));
                if out.len() > cap {
                    return Err(too_many(cap));
                }
            }
        }
        out.retain(|&time| start < time && time < end);
        out.sort_by(f64::total_cmp);
        out.dedup();
        Ok(out)
    }
}

fn too_many(cap: usize) -> MantraError {
    MantraError::Unsupported(format!(
        "a calendar clock would stop one subject's solve more than {cap} times over its records \
(issue #303)"
    ))
}

/// Days from 1970-01-01 to `date` (Hinnant's `days_from_civil`).
pub fn days_since_epoch(date: Date) -> i64 {
    let (y, m, d) = (
        i64::from(date.year()),
        i64::from(date.month()),
        i64::from(date.day()),
    );
    let y = if m <= 2 { y - 1 } else { y };
    let era = if y >= 0 { y } else { y - 399 } / 400;
    let yoe = y - era * 400;
    let mp = (m + 9) % 12;
    let doy = (153 * mp + 2) / 5 + d - 1;
    let doe = yoe * 365 + yoe / 4 - yoe / 100 + doy;
    era * 146_097 + doe - 719_468
}

#[cfg(test)]
mod tests {
    use super::*;

    fn new_york() -> Calendar {
        Calendar {
            origin_time: 0.0,
            // 20:00 EDT on Saturday 2 November 2024.
            origin: parse_instant("2024-11-03T00:00:00Z").unwrap(),
            zone: time_zone("America/New_York").unwrap(),
            seconds_per_unit: 3600.0,
        }
    }

    #[test]
    fn a_projection_reads_civil_time_in_the_declared_zone_across_a_fold() {
        let calendar = new_york();
        // 20:00 EDT, midnight, 01:30 EDT, 01:30 EST (the fold), 23:00 EST.
        let cases = [
            (0.0, 20.0),
            (4.0, 0.0),
            (5.5, 1.5),
            (6.5, 1.5),
            (28.0, 23.0),
        ];
        for (time, hour) in cases {
            assert!((calendar.project(time, Projection::TimeOfDay) - hour).abs() < 1e-12);
        }
        assert_eq!(calendar.project(1.0, Projection::DayOfWeek), 6.0);
        assert_eq!(calendar.project(5.0, Projection::DayOfWeek), 7.0);
        assert_eq!(calendar.project(30.0, Projection::DayOfWeek), 1.0);
        assert_eq!(calendar.project(5.0, Projection::DayOfYear), 308.0);
        assert_eq!(calendar.project(5.0, Projection::DateOrdinal), 20030.0);
        // Midnights at 4 and 29 (Sunday has 25 hours), the transition at 6.
        assert_eq!(
            calendar
                .changes(0.0, 36.0, Projection::TimeOfDay, 100)
                .unwrap(),
            vec![4.0, 6.0, 29.0]
        );
        assert_eq!(
            calendar
                .changes(0.0, 36.0, Projection::DayOfWeek, 100)
                .unwrap(),
            vec![4.0, 29.0]
        );
    }

    #[test]
    fn a_local_reading_is_an_instant_only_through_its_zone() {
        let zone = time_zone("America/New_York").unwrap();
        let reading = parse_local("2024-11-03 01:30", "%Y-%m-%d %H:%M").unwrap();
        let first = local_instant(reading, &zone, AmbiguousLocalTime::Earlier).unwrap();
        let second = local_instant(reading, &zone, AmbiguousLocalTime::Later).unwrap();
        assert_eq!(first.0, parse_instant("2024-11-03T05:30:00Z").unwrap());
        assert_eq!(second.0, parse_instant("2024-11-03T06:30:00Z").unwrap());
        assert!(first.1.unwrap().contains("first occurrence"));
        assert!(local_instant(reading, &zone, AmbiguousLocalTime::Reject)
            .unwrap_err()
            .to_string()
            .contains("occurs twice"));
        let gap = parse_local("2024-03-10 02:30", "%Y-%m-%d %H:%M").unwrap();
        assert!(local_instant(gap, &zone, AmbiguousLocalTime::Earlier)
            .unwrap_err()
            .to_string()
            .contains("daylight-saving gap"));
        let plain = parse_local("2024-07-01 12:00", "%Y-%m-%d %H:%M").unwrap();
        assert_eq!(
            local_instant(plain, &zone, AmbiguousLocalTime::Reject).unwrap(),
            (parse_instant("2024-07-01T16:00:00Z").unwrap(), None)
        );
        assert!(time_zone("Mars/Olympus_Mons").is_err());
        assert!(parse_instant("2024-11-03 00:00").is_err());
    }

    #[test]
    fn a_projection_with_more_changes_than_its_cap_is_refused() {
        let calendar = new_york();
        // Two midnights (4, 29) fit a cap of two; the fold transition at 6 is a third.
        let message = calendar
            .changes(0.0, 36.0, Projection::TimeOfDay, 2)
            .unwrap_err()
            .to_string();
        assert!(
            message.contains("would stop one subject's solve more than 2 times"),
            "{message}"
        );
        assert_eq!(
            calendar
                .changes(0.0, 36.0, Projection::DayOfWeek, 2)
                .unwrap(),
            vec![4.0, 29.0]
        );
        // A cap of one is exceeded at the second midnight already.
        assert!(calendar
            .changes(0.0, 36.0, Projection::DayOfWeek, 1)
            .unwrap_err()
            .to_string()
            .contains("more than 1 times"));
        // The event time of an instant inverts the instant of an event time.
        let instant = calendar.instant(5.5);
        assert_eq!(calendar.event_time(instant), 5.5);
    }

    #[test]
    fn a_local_reading_outside_its_format_is_refused_by_name() {
        let message = parse_local("03/11/2024 01:30", "%Y-%m-%d %H:%M")
            .unwrap_err()
            .to_string();
        assert!(
            message.contains("`03/11/2024 01:30` is not a local time in format `%Y-%m-%d %H:%M`"),
            "{message}"
        );
    }

    #[test]
    fn the_epoch_day_count_is_the_civil_one() {
        assert_eq!(days_since_epoch(Date::constant(1970, 1, 1)), 0);
        assert_eq!(days_since_epoch(Date::constant(2000, 3, 1)), 11_017);
        assert_eq!(days_since_epoch(Date::constant(1969, 12, 31)), -1);
        assert_eq!(days_since_epoch(Date::constant(2024, 2, 29)), 19_782);
    }
}
