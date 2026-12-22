use strict;
use warnings;
use Cwd qw(abs_path);
use Digest::SHA;
use Fcntl qw(:DEFAULT :flock);
use File::Copy qw(copy);
use File::Find;
use File::Temp qw(tempdir);
use JSON::PP;
use POSIX qw(strftime);

umask 077;
$ENV{LC_ALL} = 'C';
my $deadline = time + 1800;
my ($tmp,$out,$input,$here) = map { abs_path($_) or die "path" } (@ENV{qw(TMPDIR OUT GPU_INPUTS)}, '.');
die unless `/usr/bin/uname -s` eq "Darwin\n" && `/usr/bin/uname -m` eq "arm64\n";
for ($out,$input,$here) { die if index("$_/", "$tmp/") == 0 || index("$tmp/", "$_/") == 0 }
opendir my $dir, $out or die $!;
die if grep { !/^\.{1,2}$/ } readdir $dir;
closedir $dir;
system('/usr/bin/shasum','-a','256','--strict','-c','SHA256SUMS') == 0 or die 'bundle';
mkdir "$tmp/m5warm.noindex" or die $!;
my $work = tempdir('run.XXXXXX', DIR => "$tmp/m5warm.noindex", CLEANUP => 0);
my $cache = 'Library/Caches/tensil/metal-source-v1';
my $res = "$work/out";
for ($res,"$res/objects","$work/bin","$work/model") { mkdir $_ or die $! }
sub stamp { strftime('%Y-%m-%dT%H:%M:%SZ',gmtime) }
sub row {
    my $path = shift;
    open my $f, '>>', "$res/$path" or die $!;
    print $f join("\t",@_),"\n" or die $!;
    close $f or die $!;
}
sub mark { row('phases.tsv',@_,stamp()) }
sub digest {
    sysopen my $f, $_[0], O_RDONLY | O_NOFOLLOW or die $!;
    die unless -f $f;
    return Digest::SHA->new(256)->addfile($f)->hexdigest;
}
sub meta {
    open my $f,'-|',"$work/bin/snapshot", @_ or die $!;
    my @lines = <$f>;
    close $f or die 'unsafe snapshot';
    return join('',sort @lines);
}
sub snapshot {
    my ($label,$home,$cwd) = @_;
    my $data = meta($home,$cwd);
    my ($dev,$ino) = $data =~ /^home\t(\d+)\t(\d+)\t/m or die;
    my %entries;
    for my $slot (qw(writer reader)) {
        next unless $data =~ /^$slot\t/m;
        my $file = "$home/$cache/$slot";
        my $hash = digest($file);
        my $object = "$res/objects/$hash";
        copy($file,$object) or die $! unless -e $object;
        die unless digest($object) eq $hash;
        $entries{$slot} = $hash;
    }
    die 'snapshot changed' unless meta($home,$cwd) eq $data;
    row("$label.json",encode_json({home=>$home, dev=>0+$dev, ino=>0+$ino, mode=>0700,
        empty=>($data =~ /^Library\t/m ? JSON::PP::false : JSON::PP::true), entries=>\%entries}));
    chomp $data;
    row("$label.meta",$data);
}
my ($pid,$lock);
sub lock_edge {
    my @s = stat $lock or die $!;
    row('lock.tsv',shift,$$,stamp(),"$work/home-G/$cache",@s[0,1]);
}
sub run {
    mark('staging','begin');
    my %pins;
    for my $list (qw(model bins helper)) {
        open my $f,'<',"$list.sha256" or die $!;
        while (<$f>) {
            my ($sha,$name) = split;
            my $src = "$input/$name";
            die unless digest($src) eq $sha;
            if ($list eq 'model') {
                symlink $src,"$work/model/$name" or die $!;
            } else {
                my $bin = "$work/bin/$name";
                copy($src,$bin) && chmod(0500,$bin) && digest($bin) eq $sha or die $name;
                system('/usr/bin/codesign','--verify','--strict',$bin) == 0 or die $name;
                $pins{$name} = $sha;
            }
        }
    }
    row('launcher.tsv',$$,0+$>, $work);
    mark('staging','end');
    mark('settle','begin');
    sleep 15;
    mark('settle','end');
    open my $schedule,'<','schedule' or die $!;
    while (my $label = <$schedule>) {
        chomp $label;
        my ($block,$arm) = split /-/, $label;
        if ($block eq 'bypass' && !$lock) {
            my $path = "$work/home-G/$cache";
            die unless abs_path($path) eq $path;
            sysopen $lock,$path,O_RDONLY|O_DIRECTORY|O_NOFOLLOW or die $!;
            fcntl($lock,F_SETFD,FD_CLOEXEC) or die $!;
            flock($lock,LOCK_EX|LOCK_NB) or die $!;
            lock_edge('acquired');
        }
        my $home = "$work/home-".($block eq 'empty' ? $label : $arm);
        my $cwd = "$work/cwd-$label";
        mkdir $cwd or die $!;
        if ($block eq 'first' || $block eq 'empty') { mkdir $home or die $! }
        snapshot("$label.before",$home,$cwd);
        my $bin = "$work/bin/$arm";
        my $raw = "$work/$label.logits.jsonl";
        die unless digest($bin) eq $pins{$arm};
        my $left = $deadline-time;
        die 'deadline' if $left < 60;
        mark($label,'begin');
        row("$label.receipt",$label,$bin,$pins{$arm},stamp(),"PATH=/usr/bin:/bin LC_ALL=C HOME=$home TMPDIR=$cwd TENSIL_VTAG_RECEIPTS=1");
        $pid = fork();
        die $! unless defined $pid;
        if (!$pid) {
            chdir $cwd or POSIX::_exit(125);
            open STDIN,'<','/dev/null' or POSIX::_exit(125);
            open STDOUT,'>',"$res/$label.jsonl" or POSIX::_exit(125);
            open STDERR,'>',"$res/$label.err" or POSIX::_exit(125);
            %ENV = (PATH=>'/usr/bin:/bin',LC_ALL=>'C',HOME=>$home,TMPDIR=>$cwd,TENSIL_VTAG_RECEIPTS=>'1');
            exec $bin,'metal',"$work/model","$here/fixture/request.json",512,$raw or POSIX::_exit(127);
        }
        row('pids.tsv',$label,$pid);
        local $SIG{ALRM} = sub { row('timeouts.tsv',$label,'timeout'); die 'timeout' };
        alarm($left < 300 ? $left : 300);
        waitpid($pid,0) == $pid or die $!;
        my $rc = $?;
        alarm 0;
        my $worker = $pid;
        undef $pid;
        mark($label,'end');
        row('exits.tsv',$label,$rc & 127 ? 128+($rc & 127) : $rc >> 8);
        snapshot("$label.after",$home,$cwd);
        die "failed $label" if $rc;
        my $sha = digest($raw);
        system('/usr/bin/gzip','-n','-6',$raw) == 0 or die 'gzip';
        my $hash = digest("$raw.gz");
        row('captures.tsv',$label,$worker,$pins{$arm},$sha,$hash);
        my $dst = "$res/$hash.logits.jsonl.gz";
        if (-e $dst) { system('/usr/bin/cmp',"$raw.gz",$dst) == 0 or die 'collision' }
        else { rename "$raw.gz",$dst or die $! }
        row("$label.capture",$hash);
    }
    if ($lock) { lock_edge('release'); close $lock or die $! }
}
$SIG{INT} = $SIG{TERM} = sub { die 'signal' };
eval { run() };
my $error = $@;
alarm 0;
if ($pid) { kill 'KILL',$pid; waitpid($pid,0) }
warn $error if $error;
chdir $res or die $!;
my @files;
my $bytes = 0;
find({no_chdir=>1,wanted=>sub { if (-f $_) { push @files,$_; $bytes += -s $_ } }},'.');
if ($bytes > 267386880) {
    warn "oversize $bytes\n";
    $error = 'oversize';
    @files = grep { !/\.logits\.jsonl\.gz$/ } @files;
}
mkdir "$out/objects" or die $!;
for my $file (sort @files) {
    copy($file,"$out/$file") or die $!;
    row('SHA256SUMS',digest("$out/$file")."  $file");
}
copy('SHA256SUMS',"$out/SHA256SUMS") or die $!;
print 'SEAL ',digest("$out/SHA256SUMS"),"\n";
exit($error ? 6 : 0);
